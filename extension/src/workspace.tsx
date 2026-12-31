import { createRoot } from "react-dom/client";
import { surfaceBrokerNamespace } from "./lib/broker-namespace";
import { WorkspaceShell } from "./shell/WorkspaceShell";
import "./styles.css";

async function mount() {
  const brokerNamespace = await surfaceBrokerNamespace();
  createRoot(document.getElementById("root")!).render(<WorkspaceShell brokerNamespace={brokerNamespace} />);
}

void mount();
