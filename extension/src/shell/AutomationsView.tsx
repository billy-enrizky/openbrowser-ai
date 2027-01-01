import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { Badge, Button, Card, CardHeader, EmptyState, Field, Input, Select, Skeleton } from "../components/ui";
import { BrokerError, type BrokerClient, type Capabilities } from "../lib/protocol";
import {
  DAY_SHORT,
  DEFAULT_WHEN,
  describeSchedule,
  formatMoment,
  nextRunWords,
  RESULT_WORDS,
  scheduleToWhen,
  WHEN_CHOICES,
  whenToSchedule,
  type WhenForm,
  type WhenKind,
} from "../lib/automation-schedule";
import { projectDisplayLabel } from "../lib/project-label";
import { useWorkspaceStore } from "../state/store";
import type { Automation, Project } from "../lib/workspace-types";

/** The broker writes these sentences for people, so they are shown as they are. */
function brokerSentence(caught: unknown, fallback: string): string {
  if (caught instanceof BrokerError) {
    const text = caught.message.replace(/^ ?[a-z]+(?:_[a-z]+)+: /, "").trim();
    if (text) return text;
  }
  return caught instanceof Error && caught.message ? caught.message : fallback;
}

interface Form {
  name: string;
  prompt: string;
  harnessId: string;
  modelId: string;
  project: string;
  canChangeFiles: boolean;
  when: WhenForm;
}

const EMPTY_FORM: Form = { name: "", prompt: "", harnessId: "", modelId: "", project: "", canChangeFiles: false, when: DEFAULT_WHEN };

function formFrom(automation: Automation): Form {
  return {
    name: automation.name,
    prompt: automation.prompt,
    harnessId: automation.harness_id ?? "",
    modelId: automation.model_id ?? "",
    project: automation.cwd ?? "",
    canChangeFiles: automation.can_change_files === true,
    when: scheduleToWhen(automation.schedule),
  };
}

function agentsOf(capabilities: Capabilities | null) {
  return (capabilities?.harnesses ?? []).filter((harness) => harness.available !== false && harness.supports?.agent_run);
}

export function AutomationsView({ broker, onOpenThread }: { broker: BrokerClient; onOpenThread?: (threadId: string) => void }) {
  const capabilities = useWorkspaceStore((state) => state.capabilities);
  const connected = broker.status === "connected";
  const [automations, setAutomations] = useState<Automation[]>([]);
  const [projects, setProjects] = useState<Project[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<{ scope: "list" | "action"; message: string } | null>(null);
  const [form, setForm] = useState<Form>(EMPTY_FORM);
  const [editing, setEditing] = useState<string | null>(null);
  const [formOpen, setFormOpen] = useState(false);
  const [saving, setSaving] = useState(false);
  const [busy, setBusy] = useState<{ id: string; action: "run" | "pause" | "delete" } | null>(null);
  const loadSequence = useRef(0);

  const load = useCallback(async () => {
    const sequence = ++loadSequence.current;
    setLoading(true);
    try {
      const [result, folders] = await Promise.all([
        broker.request("automation.list"),
        broker.request("project.list").catch(() => ({ projects: [] })),
      ]);
      if (sequence !== loadSequence.current) return;
      setAutomations(Array.isArray(result?.automations) ? result.automations : []);
      setProjects(Array.isArray(folders?.projects) ? folders.projects : []);
      setError((current) => (current?.scope === "list" ? null : current));
    } catch (caught) {
      if (sequence !== loadSequence.current) return;
      setError({ scope: "list", message: brokerSentence(caught, "Could not load your automations.") });
    } finally {
      if (sequence === loadSequence.current) setLoading(false);
    }
  }, [broker]);

  useEffect(() => {
    if (!connected) {
      setLoading(false);
      return;
    }
    void load();
    return () => {
      loadSequence.current += 1;
    };
  }, [connected, load]);

  // A run starts, ends or waits for an answer: read the list again so the result is true.
  useEffect(() => {
    if (!connected) return;
    return broker.onEvent((event) => {
      if (event.event.startsWith("automation.") || event.event === "run.completed" || event.event === "run.failed" || event.event === "run.stopped") {
        void load();
      }
    });
  }, [broker, connected, load]);

  const agents = agentsOf(capabilities);
  const chosenAgent = agents.find((agent) => agent.id === form.harnessId);
  const models = chosenAgent?.models ?? [];
  const set = <K extends keyof Form>(key: K, value: Form[K]) => setForm((current) => ({ ...current, [key]: value }));
  const setWhen = (patch: Partial<WhenForm>) => setForm((current) => ({ ...current, when: { ...current.when, ...patch } }));

  const save = async () => {
    if (saving || busy) return;
    const when = whenToSchedule(form.when);
    if ("problem" in when) {
      setError({ scope: "action", message: when.problem });
      return;
    }
    const body = {
      name: form.name,
      prompt: form.prompt,
      harness_id: form.harnessId,
      model_id: form.modelId,
      cwd: form.project,
      can_change_files: form.canChangeFiles,
      schedule: when.schedule,
    };
    setSaving(true);
    try {
      if (editing) {
        await broker.request("automation.update", { automation_id: editing, patch: { ...body, enabled: true } });
      } else {
        await broker.request("automation.create", { ...body, enabled: true });
      }
      setForm(EMPTY_FORM);
      setEditing(null);
      setFormOpen(false);
      setError(null);
      await load();
      toast.success(editing ? "Automation changed" : "Automation added");
    } catch (caught) {
      setError({ scope: "action", message: brokerSentence(caught, "Could not save this automation.") });
    } finally {
      setSaving(false);
    }
  };

  const runNow = async (automation: Automation) => {
    setBusy({ id: automation.automation_id, action: "run" });
    try {
      await broker.request("automation.run_now", { automation_id: automation.automation_id });
      setError(null);
      toast.success("The agent started. Open its thread under Recent runs.");
    } catch (caught) {
      setError({ scope: "action", message: brokerSentence(caught, "Could not start this automation.") });
    } finally {
      setBusy(null);
      await load();
    }
  };

  const toggle = async (automation: Automation) => {
    setBusy({ id: automation.automation_id, action: "pause" });
    try {
      await broker.request("automation.update", { automation_id: automation.automation_id, patch: { enabled: !automation.enabled } });
      setError(null);
      await load();
    } catch (caught) {
      setError({ scope: "action", message: brokerSentence(caught, automation.enabled ? "Could not pause this automation." : "Could not turn this automation on.") });
    } finally {
      setBusy(null);
    }
  };

  const remove = async (automation: Automation) => {
    setBusy({ id: automation.automation_id, action: "delete" });
    try {
      await broker.request("automation.delete", { automation_id: automation.automation_id });
      if (editing === automation.automation_id) {
        setEditing(null);
        setFormOpen(false);
        setForm(EMPTY_FORM);
      }
      setError(null);
      await load();
      toast.success("Automation deleted");
    } catch (caught) {
      setError({ scope: "action", message: brokerSentence(caught, "Could not delete this automation.") });
    } finally {
      setBusy(null);
    }
  };

  const startEditing = (automation: Automation) => {
    setEditing(automation.automation_id);
    setForm(formFrom(automation));
    setFormOpen(true);
    setError(null);
  };
  const startNew = () => {
    setEditing(null);
    setForm(EMPTY_FORM);
    setFormOpen(true);
    setError(null);
  };
  const stopEditing = () => {
    setEditing(null);
    setFormOpen(false);
    setForm(EMPTY_FORM);
    setError(null);
  };

  const sorted = automations;
  const canSave = form.name.trim() !== "" && form.prompt.trim() !== "" && !saving && busy === null;

  return (
    <div className="view-stack">
      <header className="view-header">
        <h1>Automations</h1>
        <div className="button-row">
          <Button variant="secondary" data-testid="automations-refresh" loading={loading} disabled={loading} onClick={() => void load()}>Refresh</Button>
          {formOpen ? null : <Button variant="primary" data-testid="automation-new" onClick={startNew}>New automation</Button>}
        </div>
      </header>
      <p className="muted" data-testid="automations-note">Your computer must be on. Chrome can be closed. After a restart, open Chrome once.</p>
      {error ? (
        <div className="resource-state resource-state-error" role="alert" data-testid="automations-error">
          <span>{error.message}</span>
          {error.scope === "list" ? (
            <Button variant="secondary" size="sm" data-testid="automations-retry" loading={loading} onClick={() => void load()}>Retry</Button>
          ) : (
            <Button variant="secondary" size="sm" data-testid="automations-error-dismiss" onClick={() => setError(null)}>Dismiss</Button>
          )}
        </div>
      ) : null}
      {loading && automations.length === 0 ? <Skeleton rows={4} label="Loading your automations" /> : null}
      {!loading && !error && sorted.length === 0 ? (
        <EmptyState
          title={connected ? "No automations yet" : "OpenBrowser is not connected"}
          detail={connected ? "Press New automation and an agent will do it on time." : "Connect it in Settings to see your automations."}
        />
      ) : null}
      <div className="card-grid">
        {sorted.map((automation) => {
          const agent = agents.find((item) => item.id === automation.harness_id)?.name ?? (automation.harness_id ? automation.harness_id : "First agent that is ready");
          const working = automation.last_result === "working";
          const mine = busy?.id === automation.automation_id ? busy.action : null;
          return (
            <Card key={automation.automation_id} data-testid="automation-card">
              <CardHeader
                title={automation.name}
                action={automation.enabled ? <Badge tone="success">On</Badge> : <Badge tone="warning">Off</Badge>}
              />
              <p className="muted" data-testid="automation-when">{describeSchedule(automation)}</p>
              <p data-testid="automation-next">{nextRunWords(automation)}</p>
              {automation.prompt ? <p>{automation.prompt}</p> : null}
              <p className="muted">
                {agent}
                {automation.cwd ? `, ${projectDisplayLabel(automation.cwd)}` : ""}
                {automation.can_change_files ? ", may change files" : ", read only"}
              </p>
              {automation.last_result ? (
                <p data-testid="automation-last-result">Last run: {RESULT_WORDS[automation.last_result] ?? automation.last_result}</p>
              ) : null}
              {automation.last_error ? <p className="muted" data-testid="automation-last-error">{automation.last_error}</p> : null}
              {(automation.recent ?? []).length > 0 ? (
                <div data-testid="automation-recent">
                  <strong>Recent runs</strong>
                  <ul className="automation-runs">
                    {(automation.recent ?? []).slice(0, 5).map((entry) => (
                      <li key={`${entry.at_ms}-${entry.run_id ?? entry.thread_id}`}>
                        {entry.thread_id && onOpenThread ? (
                          <Button size="sm" variant="ghost" onClick={() => onOpenThread(entry.thread_id as string)}>
                            {formatMoment(entry.at_ms)}, {RESULT_WORDS[entry.result] ?? entry.result}
                          </Button>
                        ) : (
                          <span>{formatMoment(entry.at_ms)}, {RESULT_WORDS[entry.result] ?? entry.result}</span>
                        )}
                      </li>
                    ))}
                  </ul>
                </div>
              ) : null}
              <div className="button-row">
                <Button size="sm" variant="primary" data-testid="automation-run-now" onClick={() => void runNow(automation)} loading={mine === "run"} disabled={working || busy !== null}>Run now</Button>
                <Button size="sm" variant="secondary" onClick={() => startEditing(automation)} disabled={busy !== null || saving}>Change</Button>
                <Button size="sm" variant="secondary" onClick={() => void toggle(automation)} loading={mine === "pause"} disabled={busy !== null || saving}>{automation.enabled ? "Pause" : "Turn on"}</Button>
                <Button size="sm" variant="danger" onClick={() => void remove(automation)} loading={mine === "delete"} disabled={busy !== null || saving}>Delete</Button>
              </div>
            </Card>
          );
        })}
      </div>
      {formOpen ? (
      <Card data-testid="automation-form" className="automation-form">
        <CardHeader title={editing ? "Change this automation" : "New automation"} />
        <div className="form-grid">
          <Field label="Name" htmlFor="automation-name">
            <Input id="automation-name" value={form.name} onChange={(event) => set("name", event.target.value)} placeholder="Morning summary" />
          </Field>
          <Field label="Agent" htmlFor="automation-agent">
            <Select
              id="automation-agent"
              value={form.harnessId}
              onChange={(event) => setForm((current) => ({ ...current, harnessId: event.target.value, modelId: "" }))}
            >
              <option value="">First agent that is ready</option>
              {agents.map((agent) => <option key={agent.id} value={agent.id}>{agent.name}</option>)}
            </Select>
          </Field>
          <Field label="Model" htmlFor="automation-model">
            <Select id="automation-model" value={form.modelId} disabled={!chosenAgent} onChange={(event) => set("modelId", event.target.value)}>
              <option value="">Default model</option>
              {models.map((model) => <option key={model.id} value={model.id}>{model.name}</option>)}
            </Select>
          </Field>
          <Field label="Project" htmlFor="automation-project">
            <Select id="automation-project" value={form.project} onChange={(event) => set("project", event.target.value)}>
              <option value="">No project</option>
              {projects.map((project) => <option key={project.id || project.path} value={project.path}>{projectDisplayLabel(project.path) || project.name}</option>)}
            </Select>
          </Field>
        </div>
        <Field label="What should the agent do?" htmlFor="automation-prompt">
          <textarea
            id="automation-prompt"
            className="input"
            rows={3}
            value={form.prompt}
            onChange={(event) => set("prompt", event.target.value)}
            placeholder="Summarize what changed in this project since yesterday."
          />
        </Field>
        <div className="form-grid">
          <Field label="When" htmlFor="automation-when">
            <Select id="automation-when" value={form.when.kind} onChange={(event) => setWhen({ kind: event.target.value as WhenKind })}>
              {WHEN_CHOICES.map((choice) => <option key={choice.kind} value={choice.kind}>{choice.label}</option>)}
            </Select>
          </Field>
          {form.when.kind === "every_hours" ? (
            <Field label="Hours" htmlFor="automation-hours">
              <Input id="automation-hours" type="number" min={1} max={168} value={form.when.hours} onChange={(event) => setWhen({ hours: event.target.value })} />
            </Field>
          ) : form.when.kind === "once" ? (
            <Field label="Date and time" htmlFor="automation-once">
              <Input id="automation-once" type="datetime-local" value={form.when.onceAt} onChange={(event) => setWhen({ onceAt: event.target.value })} />
            </Field>
          ) : (
            <Field label="Time" htmlFor="automation-time">
              <Input id="automation-time" type="time" value={form.when.time} onChange={(event) => setWhen({ time: event.target.value })} />
            </Field>
          )}
        </div>
        {form.when.kind === "days" ? (
          <div className="button-row" role="group" aria-label="Days" data-testid="automation-days">
            {DAY_SHORT.map((name, day) => {
              const on = form.when.days.includes(day);
              return (
                <Button
                  key={name}
                  size="sm"
                  variant={on ? "primary" : "secondary"}
                  aria-pressed={on}
                  onClick={() => setWhen({ days: on ? form.when.days.filter((item) => item !== day) : [...form.when.days, day] })}
                >
                  {name}
                </Button>
              );
            })}
          </div>
        ) : null}
        <label className="toggle-row" htmlFor="automation-edit-files">
          <input id="automation-edit-files" type="checkbox" checked={form.canChangeFiles} onChange={(event) => set("canChangeFiles", event.target.checked)} />
          <span>Let the agent change files</span>
        </label>
        <p className="muted">{form.canChangeFiles ? "The agent may edit files in this project without asking." : "The agent only reads. It asks before it changes anything."}</p>
        <div className="button-row">
          <Button variant="primary" data-testid="automation-save" onClick={() => void save()} disabled={!canSave} loading={saving}>
            {editing ? "Save changes" : "Add automation"}
          </Button>
          <Button variant="ghost" data-testid="automation-cancel" onClick={stopEditing} disabled={saving}>Cancel</Button>
        </div>
      </Card>
      ) : null}
    </div>
  );
}
