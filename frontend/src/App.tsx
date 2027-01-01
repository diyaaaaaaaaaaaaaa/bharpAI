import { Dashboard } from "./dashboard/Dashboard";
import { Landing } from "./landing/Landing";
import { MotionProvider } from "./state/motion";
import { useRoute } from "./state/route";
import { StoreProvider } from "./state/store";

export function App() {
  const route = useRoute();
  return (
    <MotionProvider>
      <StoreProvider>{route.place === "site" ? <Landing /> : <Dashboard route={route} />}</StoreProvider>
    </MotionProvider>
  );
}
