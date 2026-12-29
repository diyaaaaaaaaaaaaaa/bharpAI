"""
Keyword rules that name the cause of a failed payment from messy gateway text, and the fixed order that ignores the
cause. No model is used here. Written on RULES_DATE, before any message of the new test was written. A test pins the
fingerprint of this whole file, so any later edit fails.

They are written from the cause definitions the model gets (new_prompts.py) and general payment knowledge, and they read
exactly the text version B sends to the model: cleaned, and cut at the same length.

How a cause is named:
  1. The text is tidied: letter case, punctuation, joined words, common short forms, small typos.
  2. Every phrase below is searched for. A phrase inside a longer phrase does not count ("network down" inside "payment
     network down"), and neither does a denied one ("not declined", "timeout nahi hua").
  3. A phrase is specific (2) or general (1): "card expired" outranks "declined". The strongest cause wins.
  4. If the text says what the reason was ("declined due to timeout"), that part is read first.
  5. Nothing found, "one cause or another", or two causes equally strong: "unclear". It never guesses.
     A bare error number names no cause.
"""
import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Any, NamedTuple

from untrusted import describe_text

RULES_DATE = "2026-12-30"
UNCLEAR = "unclear"

# Messy text, whatever the cause: retry, then message, then another payment method, then a person.
# (Read by baseline_rules.next_step, like every other plan.)
FIXED_ORDER: dict[str, Any] = {
    "steps": [
        ["retry_payment", {"delay_minutes": 5}, "once"],
        ["send_recovery_message", {"channel": "sms", "template_id": "PAY_TRY_AGAIN"}, "once"],
        ["offer_alt_method", {"methods": ["upi", "wallet"]}, "once"],
    ],
    "close": "escalate_to_human",
}

# ---- tidying the text ------------------------------------------------------------------------------------------------

_SHORT_FORMS = {
    word: full
    for full, words in {
        "server": "srvr svr srv", "connection": "conn cnxn conxn", "response": "resp rsp respons respnse",
        "maintenance": "maint mntnc mtnce", "unavailable": "unavail unavl unavlbl", "balance": "bal blnce",
        "declined": "decl dcl dclnd declnd", "timeout": "tmo tmout timout tout", "blocked": "blkd blk",
        "expired": "exprd xpired", "account": "acct acc", "customer": "cust custmr", "merchant": "merch mrchnt mercht",
        "bank": "bnk", "issuer": "issr", "network": "nw ntwk netwrk nwk", "duplicate": "dup dupl",
        "cancelled": "cncl cncld cxl cxld canceled", "from": "frm", "received": "rcvd recd", "invalid": "inv invld",
        "insufficient": "insuf insuff insffcnt", "nahi": "nahin nhi nahee nai", "gaya": "gya", "kam": "kum",
        "exceeded": "excd exceded", "limit": "lmt", "not": "nt", "temporarily": "temp",
        "नहीं": "नहि नही नहिं", "खत्म": "ख़त्म", "बैलेंस": "बैलेन्स",
    }.items()
    for word in words.split()
}
# A small typo in one of these long words is repaired: 1 wrong, missing, extra or swapped letter, 2 in a very long word.
_LONG_WORDS = (
    "insufficient", "balance", "declined", "timeout", "expired", "response", "connection", "network", "server",
    "maintenance", "unavailable", "blocked", "restricted", "duplicate", "cancelled", "merchant", "invalid", "incorrect",
    "customer", "issuer", "exceeded",
)
# Words that are often written with no space between them: "insufficientfunds", "BANKSERVERERROR".
_JOINED = "|".join(sorted((
    *_LONG_WORDS, "bank", "card", "time", "out", "error", "fund", "funds", "low", "limit", "down",
    "failed", "lost", "slow", "reset", "not", "no", "by", "user", "account", "wrong",
    "cvv", "pin", "technical", "decline", "payment", "enough",
), key=len, reverse=True))
_REAL_WORDS = {"served", "serves", "severe", "expires", "decline", "declines", "timeouts", "balanced", "issued",
               "issues"}


def _distance(a: str, b: str) -> int:
    """How many letter changes turn a into b (a swap of two neighbours counts as one)."""
    rows = [list(range(len(b) + 1))]
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            best = min(rows[-1][j] + 1, row[-1] + 1, rows[-1][j - 1] + (x != y))
            if i > 1 and j > 1 and x == b[j - 2] and a[i - 2] == y:
                best = min(best, rows[-2][j - 2] + 1)
            row.append(best)
        rows.append(row)
    return rows[-1][-1]


def _repair(word: str) -> str:
    if word not in _LONG_WORDS and re.fullmatch(f"(?:{_JOINED}){{2,}}", word):
        return " ".join(re.findall(_JOINED, word))
    word = _SHORT_FORMS.get(word, word)
    if len(word) < 6 or word in _LONG_WORDS or word in _REAL_WORDS:
        return word
    allowed = 2 if len(word) >= 11 else 1
    near = [w for w in _LONG_WORDS if abs(len(w) - len(word)) <= allowed and _distance(word, w) <= allowed]
    return near[0] if len(near) == 1 else word


def _tidy(text: str) -> str:
    """Lower-case words with one space between them. " / " marks the end of a sentence or clause."""
    text = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)
    text = re.sub(r"(?<=[A-Za-z])(?=\d{2})", " ", text)                     # TIMEOUT504
    text = re.sub(r"\ba/c\b", "account", text.casefold())
    text = re.sub(r"['’`]", "", text)                                       # didn't -> didnt
    text = text.replace("\u093c", "").replace("\u0901", "\u0902")         # Hindi: one spelling for dotted letters
    text = re.sub(r"[.,;!?|\u0964](?=\s|$)", " \x00 ", text)
    kept = (c if c == "\x00" or c.isalnum() or unicodedata.category(c)[0] == "M" else " " for c in text)
    words = "".join(kept).split()
    return " ".join("/" if w == "\x00" else _repair(w) for w in words)


# ---- phrases ---------------------------------------------------------------------------------------------------------
# In a phrase, "~" allows up to three other words in between, but never a clause end or a word that starts a new
# subject.

_NEW_SUBJECT = (
    "funds?|balance|money|credit|card|limit|network|internet|connection|customer|merchant|server|system|bank|issuer|"
    "account|upi|vpa|कार्ड|बैंक|सर्वर|बैलेंस|नेटवर्क|ग्राहक"
)
_GAP = rf"(?: (?!(?:{_NEW_SUBJECT}|/)(?: |$))[^ ]+){{0,3}}?"

_BANK = (
    r"(?:bank|banks|banking|issuer|issuing bank|acquirer|acquiring bank|npci|imps|upi|visa|mastercard|rupay|"
    r"switch|cbs|"
    r"netbanking|net banking|(?:card|payment) (?:network|scheme)|hdfc|icici|sbi|axis|kotak|pnb|canara|idfc|"
    r"indusind|"
    r"बैंक|एनपीसीआई|यूपीआई)"
)
_ITS = r"(?: (?:s|ka|ke|ki|side|end|main|core|payment|का|के|की))*"
_MACHINE = r"(?:servers?|systems?|network|host|services?|site|portal|switch|api|backend|सर्वर|सिस्टम|सेवा|सेवाएं)"
_DOWN = (
    r"(?:down|offline|unavailable|not available|not reachable|unreachable|not working|not operational|inoperative|"
    r"crash(?:ed)?|malfunction\w*|outage|downtime|maintenance|overload(?:ed)?|busy|internal error|"
    r"band|thap|kharab|(?:kaam|chal)~ nahi|nahi chal|"
    r"nahi~ (?:kaam|chal)|डाउन|बंद|ठप|खराब|(?:काम|चल|उपलब्ध)~ नहीं|नहीं चल|व्यस्त|रखरखाव|मेंटेनेंस)"
)
_FAULT = (
    r"(?:error|errors|err|issue|issues|problem|problems|fault|failure|failed|glitch|dikkat|samasya|gadbad|"
    r"खराबी|समस्या|दिक्कत|त्रुटि|गड़बड़ी|गडबडी)"
)
_FUNDS = r"(?:funds?|balance|money|cash|paisa|paise|paisay|rupees|rupaye|rupaiya)"
_FUNDS_HI = r"(?:राशि|बैलेंस|शेष|धन|पैसे|पैसा|फंड|रकम|रुपये)"
_NOT_MOVED = (
    r"(?! (?:kat|kata|kate|kati|mila|mile|aaya|aaye|gaya|gaye|debit|wapas|refund|कटा|कटे|मिला|मिले|आया|आए|वापस))"
)
_LINE = r"(?:connection|network|internet|net|connectivity|signal|socket|wi ?fi|mobile data)"
_TO_BANK = r"(?: (?:to|with|from|between)(?: the)? (?:bank|issuer|server|gateway|acquirer|host|switch))?"
_SILENT = r"(?:not responding|(?:did not|didnt|does not|doesnt|failed to|stopped) respond\w*|respond~ nahi)"
_CODEWORD = (
    r"(?:cvv|cvv2|cvc|pin|mpin|otp|security code|expiry(?: date)?|card (?:number|no|details?)|सीवीवी|पिन|ओटीपी)"
)
_WRONG = r"(?:wrong|incorrect|invalid|bad|galat|mismatch\w*|गलत|अमान्य)"
_PAYEE = (
    r"(?:merchant|payee|beneficiary|receiver|recipient|seller|vendor|shop|dukandar|vyapari|व्यापारी|मर्चेंट|"
    r"दुकानदार|प्राप्तकर्ता)"
)
_PAYEE_ID = r"(?:vpa|upi id|upi address|virtual (?:payment )?address|terminal(?: id)?|mid|यूपीआई आईडी)"
_CLIENT = r"(?:customer|user|payer|buyer|shopper|card ?holder|grahak|ग्राहक|यूजर|उपयोगकर्ता)"
_STOPPED = (
    r"(?:cancel\w*|abort\w*|abandon\w*|closed|left|dropped|stopped|declined|rejected|refused|denied|dismissed|"
    r"exited|quit|"
    r"withdrew|pressed back|went back|(?:did not|didnt|not|never) (?:complete\w*|approve\w*|enter\w*|confirm\w*|"
    r"authori[sz]e)|"
    r"radd|band kar\w*|chhod\w*|chod\w*|mana|रद्द|कैंसिल|कैंसल|बंद कर|छोड|मना)"
)

_PHRASES: list[tuple[str, int, str]] = [
    # ---- network_timeout: timed out, or the connection dropped or was slow
    ("network_timeout", 2, r"time ?d? ?outs?|timing out|e ?timed ?out|e ?conn ?(?:reset|aborted|refused)|"
     r"deadline exceeded"),
    ("network_timeout", 2, r"time limit~ (?:exceeded|over|reached|crossed)|(?:time|samay)~ (?:khatam|khatm|over|"
     r"samapt|nikal)"),
    ("network_timeout", 2, rf"{_LINE}{_TO_BANK}~ (?:lost|loss|dropped|drop|disconnect|err|off|reset|broken?|"
     rf"broke|failed|failure|error|issues?|problem|"
     r"interrupted|terminated|aborted|closed|refused|unstable|slow|weak|poor|disconnected|unreachable|"
     r"unavailable|down|gone|"
     r"timed|gaya|gayi|chala|toot|tut|cut|kat|band|dikkat|kharab|nahi)"),
    ("network_timeout", 2, rf"(?:slow|poor|weak|bad|unstable|no|lost|dropped|flaky) {_LINE}|disconnected|"
     rf"packet loss|hang up|latency"),
    ("network_timeout", 2, r"(?:unable to|could not|couldnt|cannot|cant|failed to|not able to) (?:connect|"
     r"reach)|connect~ nahi"),
    ("network_timeout", 2, r"(?:no|late|delayed|without|awaiting) (?:any )?(?:response|reply|answer|"
     r"acknowledge?ment|ack)|unanswered"),
    ("network_timeout", 2, r"(?:response|reply|acknowledge?ment|ack)~ (?:not received|never (?:came|received|"
     r"arrived)|awaited|late|delayed|"
     r"missing|nahi)|(?:did not|didnt|does not|doesnt|not|never|failed to|stopped) (?:respond\w*|reply|replied|"
     r"answer\w*)"),
    ("network_timeout", 2, r"(?:did not|didnt|never|not) (?:get|got|receive|received)~ (?:response|reply|answer|"
     r"acknowledge?ment)|respond~ nahi"),
    ("network_timeout", 2, r"(?:took|taking|takes|waited|exceeded|longer than|more than)~ \d+ ?(?:s|secs?|"
     r"seconds?|ms|mins?|minutes?)"),
    ("network_timeout", 2, r"(?:took|taking|takes|waited) too long|too slow|jawab~ nahi|nahi~ jawab"),
    ("network_timeout", 2, r"टाइम ?आउट|(?:समय|टाइम)~ (?:समाप्त|खत्म|पूरा|निकल)|(?:जवाब|उत्तर|रिस्पांस|रिस्पॉन्स|"
     r"प्रतिक्रिया)~ नहीं"),
    ("network_timeout", 2, r"(?:नेटवर्क|इंटरनेट|नेट|कनेक्शन)~ (?:धीमा|स्लो|टूट|कट|बंद|समस्या|दिक्कत|नहीं|खराब|"
     r"चला|त्रुटि|विफल|डाउन)"),

    # ---- bank_server_error: the bank's, issuer's or payment network's own system
    ("bank_server_error", 2, rf"{_BANK}{_ITS}(?: {_MACHINE})*{_ITS}~ {_DOWN}"),
    ("bank_server_error", 2, rf"{_BANK}{_ITS}(?: {_MACHINE})+{_ITS}~ {_FAULT}"),
    ("bank_server_error", 2, rf"{_BANK}{_ITS}(?: {_MACHINE})+{_ITS}~ {_SILENT}"),
    ("bank_server_error", 1, rf"{_MACHINE}~ {_SILENT}|{_FAULT}~ server"),
    ("bank_server_error", 2, rf"{_BANK}{_ITS}~ (?:technical|tech|internal|server|system|takniki|तकनीकी)~ {_FAULT}"),
    ("bank_server_error", 2, rf"(?:{_DOWN}|(?:technical|internal|system|server)~ {_FAULT})(?: reported)? "
     rf"(?:at|on|with|in|from|by|of)(?: (?:the|customer|customers|your|issuing|remitter|card))* {_BANK}"),
    ("bank_server_error", 2, r"technical declined?|maintenance|system malfunction|रखरखाव|मेंटेनेंस"),
    ("bank_server_error", 2, r"cut ?off (?:is )?in (?:process|progress)|(?:day end|end of day|"
     r"eod)(?: processing)?"),
    ("bank_server_error", 1, r"(?:servers?|systems?|host|services?|site|portal|gateway|सर्वर|सिस्टम|सेवा)~ "
     rf"{_DOWN}|(?:internal )?server~ {_FAULT}|सर्वर~ {_FAULT}"),

    # ---- insufficient_funds: not enough money in the account, card limit or wallet
    ("insufficient_funds", 2, r"insufficient(?! (?:privileges?|permissions?|rights|data|information|info|details))|"
     r"insuf[^ ]*(?: ?funds?)|nsf|overdrawn|over ?limit"),
    ("insufficient_funds", 2, rf"(?:not enough|not sufficient|not adequate|(?:not|dont|doesnt|"
     rf"didnt) have~ (?:enough|sufficient|any)|low|less|no|inadequate|lacks?|lack of|"
     rf"short (?:of|on)|out of|zero|nil|kam|khali)(?: (?:of|the|any|available|sufficient|enough|account|wallet|"
     rf"card|bank|itna))* {_FUNDS}"),
    ("insufficient_funds", 2, rf"{_FUNDS}~ (?:low|not enough|not sufficient|not available|unavailable|"
     rf"inadequate|short|shortfall|"
     r"exhausted|nil|zero|kam|khatam|khatm|below|less than|doesnt cover|does not cover)"),
    ("insufficient_funds", 2, rf"{_FUNDS}~ nahi{_NOT_MOVED}|nahi~ {_FUNDS}|(?:khata|account|wallet)~ (?:khali|"
     rf"empty)|खाता~ खाली"),
    ("insufficient_funds", 2, r"(?:credit|card|wallet|spending|available)~ limit~ (?:exceed\w*|crossed|reached|"
     r"exhausted|breached|over|"
     r"used up|full|khatam|khatm|paar|cross|poori|puri)|(?:over|exceed\w*|above|beyond|crossed)~ (?:credit|card|"
     r"wallet|available|spending)~ limit"),
    ("insufficient_funds", 2, r"(?:not enough|low|no|insufficient)(?: (?:available|card|remaining))* (?:credit|"
     r"limit)(?: (?:left|available|remaining))?"),
    ("insufficient_funds", 2, rf"(?:exceed\w*|more than|greater than|higher than)(?: (?:the|available|account|"
     rf"wallet|your|current))* {_FUNDS}"),
    ("insufficient_funds", 2, r"(?<!rate )(?<!retry )(?<!attempt )(?<!attempts )(?<!pin )limit~ (?:exceed\w*|"
     r"crossed|reached|exhausted|"
     r"breached|full|khatam|khatm|paar|cross|poori|puri)|(?:over|exceed\w*|above|beyond|crossed)~ limit"),
    ("insufficient_funds", 2, rf"(?:अपर्याप्त|कम|नाकाफी|पर्याप्त नहीं)~ {_FUNDS_HI}|"
     rf"{_FUNDS_HI}~ (?:कम|अपर्याप्त|खत्म|समाप्त|नाकाफी|नहीं{_NOT_MOVED})|(?:लिमिट|सीमा)~ (?:पार|खत्म|समाप्त|"
     rf"अधिक|पूरी|ज्यादा)"),

    # ---- card_declined: refused, expired, blocked, restricted or wrong details
    ("card_declined", 2, r"card~ (?:expired?|expires|blocked|block|restricted|invalid|inactive|disabled|frozen|"
     r"lost|stolen|hot ?listed|no longer (?:valid|active)|"
     r"deactivated|suspended|closed|locked|band|galat|amanya|not (?:active|activated|enabled|supported|"
     r"permitted|allowed|valid|accepted|"
     r"recogni[sz]ed)|unsupported)"),
    ("card_declined", 2, r"(?:expired|blocked|restricted|invalid|inactive|lost|stolen|wrong|incorrect|frozen|"
     r"disabled|suspended|"
     r"unsupported|galat)(?: (?:or|the|credit|debit|atm|customers?|your|lost|stolen))* card"),
    ("card_declined", 2, rf"{_WRONG}(?: (?:card|upi|the|entered|security))* {_CODEWORD}|"
     rf"{_CODEWORD}~ (?:{_WRONG}|(?:verification )?failed|(?:not|didnt|doesnt) match\w*)"),
    ("card_declined", 2, r"card exp|exp card|card~ (?:past|crossed)~ (?:expiry|validity)|(?:expiry|"
     r"validity)~ (?:passed|over|khatam)"),
    ("card_declined", 2, r"(?:pin|cvv|otp)~ (?:tries|attempts|retries|limit)|too many~ (?:tries|attempts)|"
     r"(?:attempts?|tries)~ exceeded"),
    ("card_declined", 2, r"(?:account|khata|खाता)~ (?:blocked|block|frozen|freeze|closed|inactive|dormant|"
     r"restricted|suspended|band|बंद|ब्लॉक)"),
    ("card_declined", 2, r"suspected fraud|fraud suspected|pick ?up card|(?:international|online|"
     r"e ?com\w*)~ (?:not enabled|disabled|"
     r"not allowed|not permitted|blocked|off|band)"),
    ("card_declined", 1, r"declined?|declines|do not hono(?:u)?r|expired|blocked|restricted|not authori[sz]ed|"
     r"unauthori[sz]ed|"
     r"(?:transaction|txn) not (?:permitted|allowed)|authori[sz]ation~ (?:refused|denied|failed|rejected)"),
    ("card_declined", 1, r"(?:bank|issuer|card)~ (?:refused|refuses|rejected|reject|denied|turned down|"
     r"not approved?|disapproved|(?:did not|didnt|does not) approve|mana|"
     r"मना|अस्वीकार|अस्वीकृत|रिजेक्ट|डिक्लाइन)|(?:refused|rejected|denied|not approved|turned down)~ (?:bank|"
     r"issuer|card)"),
    ("card_declined", 1, r"अस्वीकार|अस्वीकृत|डिक्लाइन"),
    ("card_declined", 2, r"कार्ड~ (?:ब्लॉक|बंद|एक्सपायर|अमान्य|समाप्त|खत्म|निष्क्रिय|मान्य नहीं|चोरी|गुम|गलत)|"
     r"(?:अमान्य|गलत|एक्सपायर|ब्लॉक) कार्ड"),

    # ---- other: a clear cause that is none of the four
    ("other", 2, r"duplicated?|already~ (?:paid|processed|completed|captured|done|settled|successful|exists)|"
     r"paid twice|double (?:payment|transaction|txn|charge)|"
     r"do baar|pehle (?:hi|se)~ (?:paid|ho|kiya|kar)|डुप्लीकेट|दो बार|पहले (?:ही|से)~ (?:हो|भुगतान|कर)"),
    ("other", 2, rf"{_CLIENT}(?: (?:ne|has|have|had|ने))?~ {_STOPPED}|"
     rf"(?:cancel\w*|abort\w*|abandon\w*|closed|declined|rejected|dropped|stopped|"
     rf"denied)(?: by)?(?: the)? {_CLIENT}"),
    ("other", 2, r"back (?:button|pressed|daba\w*)|pressed back|changed (?:his|her|their) mind|(?:closed|"
     r"left) the (?:window|tab|app|page|browser)|(?:window|tab|app|browser) closed"),
    ("other", 2, rf"{_PAYEE}(?: (?:account|id|category|code|terminal|server|site|website|vpa|upi|ka|ke|ki|का|के|"
     rf"की))*~ (?:invalid|inactive|"
     r"blocked|suspended|closed|disabled|rejected|refused|declined|unavailable|incorrect|wrong|down|errors?|"
     r"issue|problem|galat|band|"
     r"not (?:found|active|registered|available|allowed|enabled|configured|valid|accept\w*)|(?:does not|doesnt|"
     r"cannot) accept|"
     r"अमान्य|बंद|निष्क्रिय|ब्लॉक|गलत|नहीं)"),
    ("other", 2, rf"(?:invalid|incorrect|wrong|inactive|unknown|unregistered|blocked|suspended|galat|गलत|"
     rf"अमान्य)(?: the)? (?:{_PAYEE}|{_PAYEE_ID})"),
    ("other", 2, rf"{_PAYEE_ID}~ (?:invalid|inactive|incorrect|wrong|galat|not (?:found|valid|registered|active|"
     rf"available)|"
     r"does not exist|doesnt exist|गलत|अमान्य|नहीं)"),
    ("other", 2, r"(?:order|link|qr(?: code)?|mandate|collect(?: request)?|otp|offer)~ (?:expired|cancelled|"
     r"revoked|closed)"),
    ("other", 2, r"currency~ not supported|unsupported currency|(?:invalid|wrong|incorrect) amount|"
     r"amount~ (?:invalid|mismatch)|minimum amount"),
    ("other", 1, r"cancel(?:led)?|aborted|abandoned|radd|रद्द|कैंसिल"),
]


def _compile(phrase: str) -> re.Pattern[str]:
    return re.compile(rf"(?:^|(?<= ))(?:{phrase.replace('~', _GAP)})(?= |$)")


_COMPILED = [(cause, strength, _compile(phrase)) for cause, strength, phrase in _PHRASES]

# A phrase is denied by a "not" just before it, or a "nahi" / "ruled out" just after it.
_DENIED_BEFORE = re.compile(
    r"(?:^| )(?:not|never|isnt|wasnt|without|rather than|instead of|"
    r"(?<!card )(?<!txn )(?<!ref )(?<!order )(?<!error )no)"
    r"(?: (?:a|an|any|the|due|to|because|of|been|was|caused|by|related|bank|card))* $"
)
_DENIED_AFTER = re.compile(
    r"^ (?:(?:nahi|नहीं)(?: (?:hai|tha|thi|hua|hui|है|था|थी|हुआ|हुई))?(?: |$)|(?:is |was )?(?:ruled out|"
    r"not the (?:cause|reason|issue|problem)))"
)
# Where the text says what the reason was: the part after these words, or before the Hindi ones.
_REASON_AFTER = re.compile(
    r"(?:^| )(?:due to|because(?: of)?|caused by|owing to|reason|kyunki|kyonki|क्योंकि|कारण|"
    r"(?<!marked )(?<!flagged )(?<!returned )(?<!treated )(?<!shown )as) (?P<why>[^/]+)"
)
_REASON_BEFORE = re.compile(r"(?P<why>[^/]+?) (?:ki wajah se|ke karan|ke kaaran|की वजह से|के कारण)(?= |$)")


# "declined or timed out": the text itself does not know which one happened.
_EITHER = re.compile(r"^ (?:/ )?(?:or|ya|या)(?: (?:maybe|a|an|the|by|due|to))* $")


class _Found(NamedTuple):
    cause: str
    strength: int
    start: int
    end: int


def _search(text: str) -> list[_Found]:
    found = [
        _Found(cause, strength, hit.start(), hit.end())
        for cause, strength, phrase in _COMPILED for hit in phrase.finditer(text)
    ]
    # (denied phrases still hide the shorter phrases inside them)
    return [
        f for f in found
        if not any(o.start <= f.start and f.end <= o.end and o.end - o.start > f.end - f.start for o in found)
        and not _DENIED_BEFORE.search(text[:f.start]) and not _DENIED_AFTER.match(text[f.end:])
    ]


def _strongest(found: list[_Found]) -> str:
    top = max((f.strength for f in found), default=0)
    causes = {f.cause for f in found if f.strength == top}
    return causes.pop() if len(causes) == 1 else UNCLEAR


def name_cause(gateway_response: Any) -> str:
    """One of the six labels for this gateway text."""
    text = _tidy(describe_text(gateway_response)["text"])
    found = _search(text)
    if any(a.cause != b.cause and _EITHER.match(text[a.end:b.start]) for a in found for b in found):
        return UNCLEAR
    for pattern in (_REASON_AFTER, _REASON_BEFORE):
        for reason in pattern.finditer(text):
            start, end = reason.span("why")
            cause = _strongest([f for f in found if start <= f.start and f.end <= end])
            if cause != UNCLEAR:
                return cause
    return _strongest(found)


def rules_fingerprint() -> str:
    """A hash of this whole file (the phrases, the logic and the fixed order). A test pins it."""
    return hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
