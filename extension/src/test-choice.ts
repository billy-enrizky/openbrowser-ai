import { act } from "react";

/** Test helpers that drive a ComposerChoice the way a person does: open the chip, then click an option. */

async function settle() {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 0));
    await Promise.resolve();
  });
}

export async function openChoice(testId: string) {
  const chip = document.querySelector(`[data-testid=${testId}]`) as HTMLElement | null;
  if (!chip) throw new Error(`choice ${testId} is not rendered`);
  await act(async () => {
    chip.dispatchEvent(new MouseEvent("mousedown", { bubbles: true }));
    chip.click();
  });
  await settle();
}

export async function pickChoice(testId: string, value: string) {
  await openChoice(testId);
  const item = document.querySelector(`[data-testid=${testId}-option-${value}]`) as HTMLElement | null;
  if (!item) throw new Error(`choice ${testId} has no option ${value}`);
  await act(async () => {
    for (const type of ["pointerdown", "mousedown", "pointerup", "mouseup", "click"]) {
      // jsdom has no PointerEvent: a MouseEvent with the pointer type name reaches the same handlers.
      const event = new MouseEvent(type, { bubbles: true, cancelable: true, button: 0 });
      if (type.startsWith("pointer")) Object.defineProperty(event, "pointerType", { value: "mouse" });
      item.dispatchEvent(event);
    }
  });
  await settle();
}
