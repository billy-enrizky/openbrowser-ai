// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, expect, it, vi } from "vitest";
import type { BrokerClient } from "../lib/protocol";
import { useThreadList } from "./useThreadList";

let unmount = () => undefined as void;
afterEach(() => act(async () => unmount()));

it("shows the answer to the newest search, also when an older answer arrives later", async () => {
  (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
  const waiting: Array<{ method: string; query?: string; answer: (titles: string[]) => void }> = [];
  const request = vi.fn((method: string, params: { query?: string }) => new Promise((resolve) => {
    waiting.push({ method, query: params.query, answer: (titles) => resolve({ threads: titles.map((title) => ({ thread_id: title, title })) }) });
  }));
  const broker = { status: "connected", request } as unknown as BrokerClient;
  const onLoaded = vi.fn(async () => undefined);
  const root = createRoot(document.createElement("div"));
  unmount = () => root.unmount();
  let list!: ReturnType<typeof useThreadList>;
  function Probe({ query }: { query: string }) {
    list = useThreadList(broker, query, onLoaded);
    return null;
  }
  const shown = () => list.threads.map((thread) => thread.title);

  await act(async () => root.render(<Probe query="" />));
  const refreshBeforeSearch = list.refresh;
  await act(async () => void refreshBeforeSearch());
  await act(async () => root.render(<Probe query="safari" />));
  await act(async () => void refreshBeforeSearch());
  expect(waiting.map((item) => [item.method, item.query])).toEqual([["thread.list", undefined], ["thread.search", "safari"]]);

  await act(async () => waiting[1].answer(["Safari checkout"]));
  await act(async () => waiting[0].answer(["Safari checkout", "Something else"]));
  expect(shown()).toEqual(["Safari checkout"]);
  expect(list.loading).toBe(false);
  expect(onLoaded).toHaveBeenCalledTimes(1);
});
