"""
The database tables, as the code uses them. The migrations in migrations/versions/ create them, and they also hold
the rules that make the database refuse bad data. A test checks that both describe the same columns.

  cases        one row per failed payment or abandoned checkout, with its status now
  case_steps   one row per step of a case, in order: what was suggested, who decided, and what happened
  gemini_calls one row per request to Gemini, so that all workers together stay inside the free limit
  razorpay_events one row per event from Razorpay, with only the fields we need (see razorpay_events.py)
  payment_links  one row per payment link that we make at Razorpay, saved before it is made (see razorpay_actions.py)
  outbox         the messages we would send. Nothing sends them
  approval_limits the approval limit that a person chose, one row per change. The newest row counts (approval_limit.py)

The queue has no table of its own: the next job of a case is a time in its row. So a result and the next job are always
saved together, and a case can never have two jobs.

Money is whole paise (BIGINT). Every time is a TIMESTAMPTZ, written and read in UTC.
"""
from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Identity,
    Index,
    Integer,
    MetaData,
    Table,
    Text,
    UniqueConstraint,
    Uuid,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB

metadata = MetaData()

# The statuses in which a case waits for a person. The index below serves exactly this lookup.
WAITING = ("pending_approval", "escalated", "needs_check")

cases = Table(
    "cases", metadata,
    Column("id", BigInteger, Identity(always=True), primary_key=True),
    Column("kind", Text, nullable=False),                   # payment or checkout
    Column("source", Text, nullable=False),                 # who sent the event, such as a payment service
    # its outside id: the transaction id or the session id. From Razorpay: the order id, or else the payment id
    Column("reference", Text, nullable=False),
    Column("mode", Text, nullable=False, server_default="simulated"),       # or razorpay_test. It never changes
    Column("customer_id", Text, nullable=False),
    Column("amount_paise", BigInteger),                     # the payment, or the value of the cart
    Column("amount_problem", Text),                         # or why there is none that can be used
    Column("status", Text, nullable=False),
    Column("close_reason", Text, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("key_base", Uuid, nullable=False, server_default=func.gen_random_uuid()),   # start of its action keys
    # The one program that works on the case now, and until when. Both empty: nobody.
    Column("claimed_by", Uuid),
    Column("claim_ends_at", DateTime(timezone=True)),
    # The next job. An open case has either a job or a program that works on it, never neither and never both.
    Column("next_run_at", DateTime(timezone=True)),
    Column("tries", Integer, nullable=False, server_default="0"),       # tries in a row in which no action was reached
    # payments only
    Column("gateway_response", Text),
    Column("customer_name", Text),
    Column("payment_method", Text),
    Column("failed_at", DateTime(timezone=True)),
    # checkouts only
    Column("drop_off_stage", Text),
    Column("device_type", Text),
    Column("minutes_since_dropoff", Integer),
    Column("session_signal", Text),
    UniqueConstraint("source", "kind", "reference", name="one_case_per_event"),
    Index("cases_to_work_on", text("COALESCE(claim_ends_at, next_run_at)"),
          postgresql_where=text("status = 'open'")),
    Index("cases_waiting_for_a_person", "created_at",
          postgresql_where=text("status IN ('pending_approval', 'escalated', 'needs_check')")),
)

case_steps = Table(
    "case_steps", metadata,
    Column("id", BigInteger, Identity(always=True), primary_key=True),
    Column("case_id", BigInteger, ForeignKey("cases.id"), nullable=False),
    Column("position", Integer, nullable=False),            # 1, 2, 3 ... within the case
    Column("kind", Text, nullable=False),                   # reasoning, action, error, or decision (of a person)
    Column("turn", Integer, nullable=False),
    Column("happened_at", DateTime(timezone=True), nullable=False),
    # reasoning and actions
    Column("decided_by", Text),                             # rule, model or system. A decision: person
    # reasoning
    Column("reasoning", Text),
    Column("reasoning_cut", Boolean),
    # actions
    Column("action", Text),
    Column("input", JSONB(none_as_null=True)),
    Column("outcome", Text),                                # planned, started, executed, blocked, pending_approval ...
    Column("reason", Text),
    Column("result", JSONB(none_as_null=True)),
    Column("cause", Text),
    Column("cause_from", Text),
    Column("held_paise", BigInteger),                       # the money that made an action wait for a person
    Column("held_because", Text),                           # above_the_limit, or limit_not_read
    Column("held_limit_paise", BigInteger),                 # the limit that applied then. Empty: it could not be read
    Column("started_at", DateTime(timezone=True)),          # saved before the action ran
    Column("due_at", DateTime(timezone=True)),              # when a planned action may run
    Column("action_key", Text),                             # saved with it: one key, one action, once
    # a held action can be approved until this time. An approved one may start until this time
    Column("valid_until", DateTime(timezone=True)),
    Column("approved_by", Integer),                         # the position of the decision that allows this action
    # decisions of a person (decisions.py). `outcome` is what was decided, `reason` is the note
    Column("decides", Integer),                             # the position of the held action
    # errors
    Column("error_type", Text),
    UniqueConstraint("case_id", "position", name="one_step_per_position"),
    UniqueConstraint("action_key", name="one_step_per_action_key"),
    UniqueConstraint("case_id", "decides", name="one_decision_per_held_action"),
    UniqueConstraint("case_id", "approved_by", name="one_action_per_approval"),
    *(ForeignKeyConstraint(["case_id", column], ["case_steps.case_id", "case_steps.position"],
                           name=f"{column}_a_step_of_the_same_case") for column in ("decides", "approved_by")),
    # At most one action per case may be planned or have an unknown result. The database refuses a second one.
    Index("one_unfinished_action_per_case", "case_id", unique=True,
          postgresql_where=text("outcome IN ('planned', 'started')")),
)

razorpay_events = Table(
    "razorpay_events", metadata,
    Column("id", BigInteger, Identity(always=True), primary_key=True),
    Column("event_id", Text, nullable=False),               # the header x-razorpay-event-id
    Column("event_type", Text, nullable=False),
    Column("payment_id", Text),
    Column("order_id", Text),
    Column("happened_at", DateTime(timezone=True)),
    Column("received_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    # payment.failed only
    Column("amount_paise", BigInteger),
    Column("currency", Text),
    Column("payment_method", Text),
    Column("reason", Text),
    Column("description", Text),                            # Razorpay's error text, without private data
    Column("error_code", Text),                             # these three are only shown to a person. No rule reads
    Column("error_source", Text),                           # them, and the AI never sees them
    Column("error_step", Text),
    Column("failed_at", DateTime(timezone=True)),
    # news about one of our own links
    Column("link_id", Text),
    Column("link_reference", Text),
    # what the worker did with it. Empty: not handled yet
    Column("handled_at", DateTime(timezone=True)),
    Column("outcome", Text),
    Column("case_id", BigInteger, ForeignKey("cases.id")),  # the case whose history it belongs to
    # how often the same news came again. It was ignored each time
    Column("repeats", Integer, nullable=False, server_default="0"),
    Column("last_repeat_at", DateTime(timezone=True)),
    UniqueConstraint("event_id", name="one_row_per_event_id"),
    # A manual resend has a new event id, but the payment and the type stay the same.
    UniqueConstraint("payment_id", "event_type", name="one_event_of_a_type_per_payment"),
    Index("razorpay_events_by_order", "order_id"),
    Index("razorpay_events_by_case", "case_id"),
    Index("razorpay_events_to_handle", "id", postgresql_where=text("handled_at IS NULL")),
)

payment_links = Table(
    "payment_links", metadata,
    Column("id", BigInteger, Identity(always=True), primary_key=True),
    Column("case_id", BigInteger, ForeignKey("cases.id")),  # empty: made by check_razorpay.py
    Column("reference", Text, nullable=False),              # the key of the action that made it
    Column("amount_paise", BigInteger, nullable=False),
    # creating (or nobody knows yet), created, paid, cancelled, expired, refused, not_found
    Column("state", Text, nullable=False, server_default="creating"),
    Column("link_id", Text),
    Column("url", Text),
    Column("order_id", Text),                               # Razorpay gives a link an order of its own
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("look_at", DateTime(timezone=True), nullable=False),         # not before this time: tidying up
    Column("looks", Integer, nullable=False, server_default="0"),
    UniqueConstraint("case_id", name="one_link_per_case"),
    UniqueConstraint("reference", name="one_link_per_reference"),
    UniqueConstraint("link_id", name="one_row_per_link"),
    Index("payment_links_by_order", "order_id"),
)

outbox = Table(
    "outbox", metadata,
    Column("id", BigInteger, Identity(always=True), primary_key=True),
    Column("case_id", BigInteger, ForeignKey("cases.id"), nullable=False),
    Column("action_key", Text, nullable=False),
    Column("action", Text, nullable=False),
    Column("channel", Text, nullable=False),
    Column("message", Text, nullable=False),
    Column("saved_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    UniqueConstraint("action_key", name="one_message_per_action"),
    UniqueConstraint("case_id", "action", name="one_message_of_a_kind_per_case"),
)

# The database refuses to change, delete or truncate these rows. The amounts are whole rupees, as a person types them.
approval_limits = Table(
    "approval_limits", metadata,
    Column("id", BigInteger, Identity(always=True), primary_key=True),
    Column("old_rupees", Integer),                          # empty only in the first row
    Column("new_rupees", Integer, nullable=False),
    Column("changed_at", DateTime(timezone=True), nullable=False, server_default=func.clock_timestamp()),
)

gemini_calls = Table(
    "gemini_calls", metadata,
    Column("id", BigInteger, Identity(always=True), primary_key=True),
    Column("send_at", DateTime(timezone=True), nullable=False),
    Index("gemini_calls_by_time", "send_at"),
)
