import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import { Button, Badge, LoadingState } from "../components/ui";
import { saveBlob } from "../lib/download";
import type { BrokerClient } from "../lib/protocol";
import { userErrorMessage } from "../lib/protocol";

const PREVIEW_MAX_BYTES = 65_536;
const CHUNK_MAX_BYTES = 262_144;
const MAX_DOWNLOAD_CHUNKS = 512;
const ARTIFACT_NAME_MAX = 200;
const ARTIFACT_SOURCE_MAX = 200;
const ARTIFACT_CONTENT_MAX = 512 * 1024;
const MAX_BROKER_MESSAGE_BYTES = 1024 * 1024;
const MAX_INGEST_REQUEST_BYTES = MAX_BROKER_MESSAGE_BYTES - 2048;
const JARGON_PATTERN = /\b(?:broker|pty|rpc|cdp)\b/i;

interface ArtifactRecord {
  artifact_id: string;
  name: string;
  mime_type: string;
  source_kind: string;
  source_id: string;
  sha256: string;
  bytes: number;
  state: string;
  created_at_ms: number;
}

interface ArtifactChunk {
  artifact?: ArtifactRecord;
  offset?: number;
  next_offset?: number;
  total_bytes?: number;
  eof?: boolean;
  encoding?: string;
  data_base64?: string;
}

interface ProvenanceDraft {
  id: string;
  name: string;
  mime_type: string;
  source_kind: string;
  source_id: string;
}

function isArtifactRecord(value: unknown): value is ArtifactRecord {
  return Boolean(
    value &&
      typeof value === "object" &&
      typeof (value as ArtifactRecord).artifact_id === "string" &&
      typeof (value as ArtifactRecord).name === "string",
  );
}

function friendlyError(error: unknown, fallback: string): string {
  const guidance = userErrorMessage(error, fallback).trim();
  const raw = (error instanceof Error ? error.message.trim() : "") || guidance;
  if (!raw) return fallback;
  if (raw.startsWith("artifact_secret_exposed")) {
    return "The artifact contains secret-like material and was refused.";
  }
  if (raw.startsWith("serve_oversized") || raw.startsWith("invalid_artifact_chunk")) {
    return "The artifact could not be read within the verified size limits.";
  }
  if (raw.startsWith("invalid_artifact_metadata")) {
    return "Check the artifact name, type, and source fields.";
  }
  if (raw.startsWith("serve_unverified_artifact")) {
    return "The artifact could not be verified, so it was not served.";
  }
  if (JARGON_PATTERN.test(raw)) return guidance || fallback;
  return raw || guidance || fallback;
}

function formatBytes(value: unknown): string {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) return "unknown size";
  return `${Math.trunc(value).toLocaleString()} bytes`;
}

function formatTimestamp(value: unknown): string {
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) return "";
  return new Date(value).toLocaleString();
}

function isTextMime(mimeType: string): boolean {
  const mime = mimeType.toLowerCase();
  return (
    mime.startsWith("text/") ||
    mime === "application/json" ||
    mime === "application/xml" ||
    mime.endsWith("+json") ||
    mime.endsWith("+xml")
  );
}

function decodeBase64(value: unknown): Uint8Array {
  if (typeof value !== "string" || !value) return new Uint8Array(0);
  const binary = atob(value);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }
  return bytes;
}

async function sha256Hex(bytes: Uint8Array): Promise<string> {
  if (!globalThis.crypto?.subtle) throw new Error("SHA-256 verification is unavailable in this context.");
  const buffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
  const digest = await globalThis.crypto.subtle.digest("SHA-256", buffer);
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

function stateTone(state: string): "success" | "warning" | "danger" {
  if (state === "verified" || state === "available") return "success";
  if (state === "failed" || state === "quarantined" || state === "expired") return "danger";
  return "warning";
}

export function ArtifactsView({ broker }: { broker: BrokerClient }) {
  const [artifacts, setArtifacts] = useState<ArtifactRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [ingestName, setIngestName] = useState("");
  const [ingestMime, setIngestMime] = useState("text/plain");
  const [ingestSourceKind, setIngestSourceKind] = useState("manual");
  const [ingestSourceId, setIngestSourceId] = useState("artifacts-view");
  const [ingestContent, setIngestContent] = useState("");
  const [selectedArtifactId, setSelectedArtifactId] = useState<string | null>(null);
  const [previewText, setPreviewText] = useState<string | null>(null);
  const [previewTruncated, setPreviewTruncated] = useState(false);
  const [provenanceDraft, setProvenanceDraft] = useState<ProvenanceDraft | null>(null);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const busyRef = useRef<string | null>(null);
  const loadSequence = useRef(0);

  const beginBusy = (action: string): boolean => {
    if (busyRef.current) return false;
    busyRef.current = action;
    setBusyAction(action);
    return true;
  };

  const endBusy = () => {
    busyRef.current = null;
    setBusyAction(null);
  };

  const load = useCallback(async () => {
    const sequence = ++loadSequence.current;
    if (broker.status !== "connected") {
      setArtifacts([]);
      setLoading(false);
      setLoadError("Not connected. Connect to load artifacts.");
      return;
    }
    setLoading(true);
    setLoadError(null);
    try {
      const result = await broker.request("artifacts.list");
      if (sequence !== loadSequence.current) return;
      const list: ArtifactRecord[] = Array.isArray(result?.artifacts)
        ? result.artifacts.filter(isArtifactRecord)
        : [];
      setArtifacts(list);
      setSelectedArtifactId((current) =>
        current && list.some((artifact) => artifact.artifact_id === current) ? current : null,
      );
    } catch (error) {
      if (sequence !== loadSequence.current) return;
      setLoadError(friendlyError(error, "Could not load artifacts."));
    } finally {
      if (sequence === loadSequence.current) setLoading(false);
    }
  }, [broker]);

  useEffect(() => {
    void load();
    return () => {
      loadSequence.current += 1;
    };
  }, [load]);

  useEffect(() => {
    if (!selectedArtifactId) {
      setPreviewText(null);
      setPreviewTruncated(false);
      return;
    }
    if (artifacts.length > 0 && !artifacts.some((artifact) => artifact.artifact_id === selectedArtifactId)) {
      setSelectedArtifactId(null);
      setPreviewText(null);
      setPreviewTruncated(false);
    }
  }, [artifacts, selectedArtifactId]);

  const visibleArtifacts = useMemo(() => {
    const needle = query.trim().toLowerCase();
    if (!needle) return artifacts;
    return artifacts.filter((artifact) =>
      [artifact.name, artifact.mime_type, artifact.source_kind, artifact.source_id, artifact.sha256, artifact.state]
        .some((value) => String(value ?? "").toLowerCase().includes(needle)),
    );
  }, [artifacts, query]);

  const selectedArtifact = useMemo(
    () => artifacts.find((artifact) => artifact.artifact_id === selectedArtifactId) ?? null,
    [artifacts, selectedArtifactId],
  );

  const previewArtifact = async (artifact: ArtifactRecord) => {
    if (!beginBusy(`preview:${artifact.artifact_id}`)) return;
    setActionError(null);
    try {
      const result = await broker.request("artifacts.read", {
        artifact_id: artifact.artifact_id,
        offset: 0,
        max_bytes: PREVIEW_MAX_BYTES,
      }) as ArtifactChunk;
      const bytes = decodeBase64(result?.data_base64);
      const text = isTextMime(artifact.mime_type)
        ? new TextDecoder("utf-8", { fatal: false }).decode(bytes)
        : "[Binary preview unavailable. Download the artifact to inspect it.]";
      setSelectedArtifactId(artifact.artifact_id);
      setPreviewText(text);
      setPreviewTruncated(!result?.eof);
    } catch (error) {
      const message = friendlyError(error, "Could not preview the artifact.");
      setActionError(message);
      toast.error(message);
    } finally {
      endBusy();
    }
  };

  const downloadArtifact = async (artifact: ArtifactRecord) => {
    if (!beginBusy(`download:${artifact.artifact_id}`)) return;
    setActionError(null);
    try {
      const chunks: Uint8Array[] = [];
      let offset = 0;
      let completed = false;
      for (let count = 0; count < MAX_DOWNLOAD_CHUNKS; count += 1) {
        const result = await broker.request("artifacts.read", {
          artifact_id: artifact.artifact_id,
          offset,
          max_bytes: CHUNK_MAX_BYTES,
        }) as ArtifactChunk;
        const bytes = decodeBase64(result?.data_base64);
        chunks.push(bytes);
        if (result?.eof) {
          completed = true;
          break;
        }
        const next = Number(result?.next_offset);
        if (!Number.isFinite(next) || next <= offset) {
          throw new Error("Artifact read did not advance.");
        }
        offset = next;
      }
      if (!completed) throw new Error("Artifact download exceeded the chunk limit.");
      const total = chunks.reduce((sum, chunk) => sum + chunk.byteLength, 0);
      if (Number.isFinite(artifact.bytes) && total !== artifact.bytes) {
        throw new Error("Artifact size changed during download.");
      }
      const combined = new Uint8Array(total);
      let cursor = 0;
      for (const chunk of chunks) {
        combined.set(chunk, cursor);
        cursor += chunk.byteLength;
      }
      const digest = await sha256Hex(combined);
      if (digest !== artifact.sha256) {
        throw new Error("Artifact digest verification failed.");
      }
      const blob = new Blob([combined.buffer], { type: artifact.mime_type || "application/octet-stream" });
      saveBlob(artifact.name, blob);
      toast.success("Artifact download prepared");
    } catch (error) {
      const message = friendlyError(error, "Could not download the artifact.");
      setActionError(message);
      toast.error(message);
    } finally {
      endBusy();
    }
  };

  const ingestArtifact = async () => {
    if (!ingestContent.trim()) {
      const message = "Enter artifact content.";
      setActionError(message);
      toast.error(message);
      return;
    }
    const byteLength = new TextEncoder().encode(ingestContent).byteLength;
    if (byteLength > ARTIFACT_CONTENT_MAX) {
      const message = "Artifact text is limited to 512 KiB for single-message ingest.";
      setActionError(message);
      toast.error(message);
      return;
    }
    const requestPayload = {
      name: ingestName.trim() || "artifact.txt",
      mime_type: ingestMime.trim() || "text/plain",
      source_kind: ingestSourceKind.trim() || "manual",
      source_id: ingestSourceId.trim() || "artifacts-view",
      content: ingestContent,
    };
    const requestBytes = new TextEncoder().encode(JSON.stringify(requestPayload)).byteLength;
    if (requestBytes > MAX_INGEST_REQUEST_BYTES) {
      const message = "Artifact text exceeds the 1 MiB single-message broker limit. Use a smaller text artifact.";
      setActionError(message);
      toast.error(message);
      return;
    }
    if (!beginBusy("ingest")) return;
    setActionError(null);
    try {
      const result = await broker.request("artifacts.ingest", requestPayload);
      const created = result?.artifact as ArtifactRecord | undefined;
      if (created?.artifact_id) {
        setArtifacts((current) => [created, ...current.filter((artifact) => artifact.artifact_id !== created.artifact_id)]);
        setSelectedArtifactId(created.artifact_id);
        setPreviewText(isTextMime(created.mime_type) ? ingestContent : "[Binary preview unavailable. Download the artifact to inspect it.]");
        setPreviewTruncated(false);
      } else {
        await load();
      }
      setIngestName("");
      setIngestContent("");
      toast.success("Artifact ingested and verified");
    } catch (error) {
      const message = friendlyError(error, "Could not ingest the artifact.");
      setActionError(message);
      toast.error(message);
    } finally {
      endBusy();
    }
  };

  const beginProvenanceEdit = (artifact: ArtifactRecord) => {
    if (busyRef.current) return;
    setProvenanceDraft({
      id: artifact.artifact_id,
      name: artifact.name,
      mime_type: artifact.mime_type,
      source_kind: artifact.source_kind,
      source_id: artifact.source_id,
    });
    setActionError(null);
  };

  const saveProvenance = async () => {
    if (!provenanceDraft) return;
    if (!beginBusy(`provenance:${provenanceDraft.id}`)) return;
    setActionError(null);
    try {
      const result = await broker.request("artifacts.provenance.update", {
        artifact_id: provenanceDraft.id,
        name: provenanceDraft.name.trim(),
        mime_type: provenanceDraft.mime_type.trim(),
        source_kind: provenanceDraft.source_kind.trim(),
        source_id: provenanceDraft.source_id.trim(),
      });
      const updated = result?.artifact as ArtifactRecord | undefined;
      if (updated?.artifact_id) {
        setArtifacts((current) =>
          current.map((artifact) => (artifact.artifact_id === updated.artifact_id ? updated : artifact)),
        );
      } else {
        await load();
      }
      setProvenanceDraft(null);
      toast.success("Artifact provenance updated");
    } catch (error) {
      const message = friendlyError(error, "Could not update the artifact provenance.");
      setActionError(message);
      toast.error(message);
    } finally {
      endBusy();
    }
  };

  const busy = busyAction !== null;

  return (
    <div className="resource-page" data-testid="artifacts-view" aria-busy={busy ? true : undefined}>
      <header className="resource-page-header">
        <div className="resource-page-heading">
          <h1>Artifacts</h1>
          <p className="resource-page-description">
            Inspect verified broker artifacts with their source, size, and digest. Artifacts are data only and never executable extension code.
          </p>
        </div>
        <div className="resource-page-count" aria-live="polite">
          {visibleArtifacts.length} {visibleArtifacts.length === 1 ? "artifact" : "artifacts"}
        </div>
      </header>

      {loading ? (
        <LoadingState className="resource-state">Loading artifacts...</LoadingState>
      ) : loadError ? (
        <div className="resource-state resource-state-error" role="alert" data-testid="artifacts-error">
          <span>{loadError}</span>
          <Button variant="secondary" size="sm" data-testid="artifacts-retry" loading={loading} onClick={() => void load()}>
            Retry
          </Button>
        </div>
      ) : (
        <>
          {actionError ? (
            <div className="resource-state resource-state-error" role="alert" data-testid="artifacts-action-error">
              {actionError}
            </div>
          ) : null}

          <section className="resource-section" aria-labelledby="artifact-ingest-heading">
            <div className="resource-section-header">
              <div className="resource-section-title-group">
                <h2 id="artifact-ingest-heading">Ingest artifact</h2>
                <span className="resource-section-meta">Text ingest up to 512 KiB in one broker message. Secret-like values are refused.</span>
              </div>
            </div>
            <div className="resource-form-grid">
              <label className="resource-field">
                <span>Name</span>
                <input
                  className="resource-input"
                  data-testid="artifact-name"
                  aria-label="Artifact name"
                  placeholder="artifact.txt"
                  maxLength={ARTIFACT_NAME_MAX}
                  disabled={busy}
                  value={ingestName}
                  onChange={(event) => setIngestName(event.target.value)}
                />
              </label>
              <label className="resource-field">
                <span>MIME type</span>
                <input
                  className="resource-input"
                  data-testid="artifact-mime"
                  aria-label="Artifact MIME type"
                  placeholder="text/plain"
                  disabled={busy}
                  value={ingestMime}
                  onChange={(event) => setIngestMime(event.target.value)}
                />
              </label>
              <label className="resource-field">
                <span>Source kind</span>
                <input
                  className="resource-input"
                  data-testid="artifact-source-kind"
                  aria-label="Artifact source kind"
                  placeholder="manual"
                  maxLength={ARTIFACT_SOURCE_MAX}
                  disabled={busy}
                  value={ingestSourceKind}
                  onChange={(event) => setIngestSourceKind(event.target.value)}
                />
              </label>
              <label className="resource-field">
                <span>Source id</span>
                <input
                  className="resource-input"
                  data-testid="artifact-source-id"
                  aria-label="Artifact source id"
                  placeholder="artifacts-view"
                  maxLength={ARTIFACT_SOURCE_MAX}
                  disabled={busy}
                  value={ingestSourceId}
                  onChange={(event) => setIngestSourceId(event.target.value)}
                />
              </label>
            </div>
            <textarea
              className="resource-textarea"
              data-testid="artifact-content"
              aria-label="Artifact content"
              placeholder="Artifact text (secret-like values are refused)"
              maxLength={ARTIFACT_CONTENT_MAX}
              disabled={busy}
              value={ingestContent}
              onChange={(event) => setIngestContent(event.target.value)}
            />
            <div className="resource-row-actions">
              <Button
                variant="primary"
                size="sm"
                data-testid="artifact-view-ingest"
                disabled={busy}
                loading={busyAction === "ingest"}
                onClick={() => void ingestArtifact()}
              >
                Ingest artifact
              </Button>
            </div>
          </section>

          <section className="resource-section" aria-labelledby="artifact-list-heading">
            <div className="resource-section-header">
              <div className="resource-section-title-group">
                <h2 id="artifact-list-heading">Verified artifacts</h2>
                <span className="resource-section-meta">Served only after digest, size, path, and secret checks pass.</span>
              </div>
              <input
                className="resource-input resource-search"
                data-testid="artifacts-search"
                aria-label="Search artifacts"
                placeholder="Search name, source, state, or digest"
                value={query}
                onChange={(event) => setQuery(event.target.value)}
              />
            </div>

            {visibleArtifacts.length === 0 ? (
              <div className="resource-empty" role="status" data-testid="artifacts-empty">
                {query.trim() ? `No artifacts match "${query.trim()}".` : "No verified artifacts stored yet."}
              </div>
            ) : (
              <div className="resource-list">
                {visibleArtifacts.map((artifact) => {
                  const editing = provenanceDraft?.id === artifact.artifact_id;
                  const previewLoading = busyAction === `preview:${artifact.artifact_id}`;
                  const downloadLoading = busyAction === `download:${artifact.artifact_id}`;
                  const provenanceLoading = busyAction === `provenance:${artifact.artifact_id}`;
                  return (
                    <article key={artifact.artifact_id} className="resource-row" data-testid={`artifact-row-${artifact.artifact_id}`}>
                      {editing && provenanceDraft ? (
                        <>
                          <div className="resource-form-grid">
                            <label className="resource-field">
                              <span>Name</span>
                              <input
                                className="resource-input"
                                aria-label="Edit artifact name"
                                disabled={busy}
                                value={provenanceDraft.name}
                                maxLength={ARTIFACT_NAME_MAX}
                                onChange={(event) =>
                                  setProvenanceDraft((current) => (current ? { ...current, name: event.target.value } : current))
                                }
                              />
                            </label>
                            <label className="resource-field">
                              <span>MIME type</span>
                              <input
                                className="resource-input"
                                aria-label="Edit artifact MIME type"
                                disabled={busy}
                                value={provenanceDraft.mime_type}
                                onChange={(event) =>
                                  setProvenanceDraft((current) => (current ? { ...current, mime_type: event.target.value } : current))
                                }
                              />
                            </label>
                            <label className="resource-field">
                              <span>Source kind</span>
                              <input
                                className="resource-input"
                                aria-label="Edit artifact source kind"
                                disabled={busy}
                                value={provenanceDraft.source_kind}
                                maxLength={ARTIFACT_SOURCE_MAX}
                                onChange={(event) =>
                                  setProvenanceDraft((current) => (current ? { ...current, source_kind: event.target.value } : current))
                                }
                              />
                            </label>
                            <label className="resource-field">
                              <span>Source id</span>
                              <input
                                className="resource-input"
                                aria-label="Edit artifact source id"
                                disabled={busy}
                                value={provenanceDraft.source_id}
                                maxLength={ARTIFACT_SOURCE_MAX}
                                onChange={(event) =>
                                  setProvenanceDraft((current) => (current ? { ...current, source_id: event.target.value } : current))
                                }
                              />
                            </label>
                          </div>
                          <div className="resource-row-actions">
                            <Button
                              variant="primary"
                              size="sm"
                              data-testid={`artifact-provenance-save-${artifact.artifact_id}`}
                              disabled={busy}
                              loading={provenanceLoading}
                              onClick={() => void saveProvenance()}
                            >
                              Save provenance
                            </Button>
                            <Button variant="ghost" size="sm" disabled={busy} onClick={() => setProvenanceDraft(null)}>
                              Cancel
                            </Button>
                          </div>
                        </>
                      ) : (
                        <>
                          <div className="resource-row-header">
                            <div className="resource-row-copy">
                              <h3 className="resource-row-title">{artifact.name || "Unnamed artifact"}</h3>
                              <p className="resource-row-meta">
                                <span>{artifact.mime_type}</span>
                                <span>{formatBytes(artifact.bytes)}</span>
                                <span>source {artifact.source_kind || "unknown"}/{artifact.source_id || "unknown"}</span>
                                {formatTimestamp(artifact.created_at_ms) ? (
                                  <span>{formatTimestamp(artifact.created_at_ms)}</span>
                                ) : null}
                              </p>
                              <p className="resource-row-meta">
                                <span className="resource-code">sha256 {artifact.sha256}</span>
                              </p>
                            </div>
                            <div className="resource-row-actions">
                              <Badge tone={stateTone(artifact.state)}>{artifact.state || "unknown"}</Badge>
                              <Button
                                variant="secondary"
                                size="sm"
                                data-testid={`artifact-open-${artifact.artifact_id}`}
                                disabled={busy}
                                loading={previewLoading}
                                onClick={() => void previewArtifact(artifact)}
                              >
                                Preview
                              </Button>
                              <Button
                                variant="secondary"
                                size="sm"
                                data-testid={`artifact-download-${artifact.artifact_id}`}
                                disabled={busy}
                                loading={downloadLoading}
                                onClick={() => void downloadArtifact(artifact)}
                              >
                                Download
                              </Button>
                              <Button
                                variant="ghost"
                                size="sm"
                                data-testid={`artifact-edit-${artifact.artifact_id}`}
                                disabled={busy}
                                onClick={() => beginProvenanceEdit(artifact)}
                              >
                                Edit provenance
                              </Button>
                            </div>
                          </div>
                        </>
                      )}
                    </article>
                  );
                })}
              </div>
            )}
          </section>

          {selectedArtifact ? (
            <section className="resource-section" aria-labelledby="artifact-preview-heading" data-testid="artifact-preview">
              <div className="resource-section-header">
                <div className="resource-section-title-group">
                  <h2 id="artifact-preview-heading">{selectedArtifact.name}</h2>
                  <span className="resource-section-meta">
                    {previewTruncated ? `Preview limited to ${formatBytes(PREVIEW_MAX_BYTES)}. Download for the full artifact.` : "Verified preview"}
                  </span>
                </div>
                <div className="resource-row-actions">
                  <Button
                    variant="secondary"
                    size="sm"
                    data-testid="artifact-preview-download"
                    disabled={busy}
                    loading={busyAction === `download:${selectedArtifact.artifact_id}`}
                    onClick={() => void downloadArtifact(selectedArtifact)}
                  >
                    Download
                  </Button>
                  <Button
                    variant="ghost"
                    size="sm"
                    disabled={busy}
                    onClick={() => {
                      setSelectedArtifactId(null);
                      setPreviewText(null);
                      setPreviewTruncated(false);
                    }}
                  >
                    Close
                  </Button>
                </div>
              </div>
              <dl className="artifact-provenance-grid">
                <div><dt>Artifact id</dt><dd className="resource-code">{selectedArtifact.artifact_id}</dd></div>
                <div><dt>Size</dt><dd>{formatBytes(selectedArtifact.bytes)}</dd></div>
                <div><dt>MIME type</dt><dd>{selectedArtifact.mime_type}</dd></div>
                <div><dt>State</dt><dd>{selectedArtifact.state}</dd></div>
                <div><dt>Source</dt><dd>{selectedArtifact.source_kind}/{selectedArtifact.source_id}</dd></div>
                <div><dt>Created</dt><dd>{formatTimestamp(selectedArtifact.created_at_ms) || "unavailable"}</dd></div>
                <div className="artifact-provenance-wide"><dt>SHA-256</dt><dd className="resource-code">{selectedArtifact.sha256}</dd></div>
              </dl>
              {previewText === null && isTextMime(selectedArtifact.mime_type) ? (
                <LoadingState className="artifact-preview-content" data-testid="artifact-preview-content">Loading preview...</LoadingState>
              ) : (
                <pre className="artifact-preview-content" data-testid="artifact-preview-content">
                  {previewText ?? "[Binary preview unavailable. Download the artifact to inspect it.]"}
                </pre>
              )}
            </section>
          ) : null}
        </>
      )}
    </div>
  );
}
