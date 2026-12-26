import { createRoot } from "react-dom/client";
import { surfaceBrokerNamespace } from "./lib/broker-namespace";
import { WorkspaceShell } from "./shell/WorkspaceShell";
import "./styles.css";

async function mount() {
  const brokerNamespace = await surfaceBrokerNamespace("sidepanel");
  createRoot(document.getElementById("root")!).render(<WorkspaceShell surface="sidepanel" brokerNamespace={brokerNamespace} />);
}

void mount();
