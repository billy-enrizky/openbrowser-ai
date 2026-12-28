import { useCallback, useRef, useState } from "react";
import { userErrorMessage, type BrokerClient } from "../lib/protocol";
import type { Thread } from "../lib/workspace-types";

/** The threads that match the search text. An answer that a newer request overtook is ignored. */
export function useThreadList(broker: BrokerClient, query: string, onLoaded: () => Promise<void>) {
  const [threads, setThreads] = useState<Thread[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const latestQuery = useRef(query);
  latestQuery.current = query;
  const newest = useRef(0);
  const refresh = useCallback(async () => {
    if (broker.status !== "connected") return;
    const request = ++newest.current;
    const text = latestQuery.current;
    setLoading(true);
    try {
      const result = await broker.request(text.trim() ? "thread.search" : "thread.list", text.trim() ? { query: text } : {});
      if (request !== newest.current) return;
      setThreads(Array.isArray(result.threads) ? result.threads : []);
      setError(null);
      await onLoaded();
    } catch (caught) {
      if (request === newest.current) setError(userErrorMessage(caught, "Could not load threads"));
    } finally {
      if (request === newest.current) setLoading(false);
    }
  }, [broker, onLoaded]);
  return { threads, loading, error, refresh };
}
