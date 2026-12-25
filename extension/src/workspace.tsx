import { createRoot } from "react-dom/client";
import { WorkspaceShell } from "./shell/WorkspaceShell";
import "./styles.css";

createRoot(document.getElementById("root")!).render(<WorkspaceShell />);
