import { act } from "@testing-library/react";
import { vi } from "vitest";

/** Stands in for the browser's WebSocket; the test plays the server. */
export class FakeSocket {
  static all: FakeSocket[] = [];
  static get last(): FakeSocket {
    return FakeSocket.all[FakeSocket.all.length - 1];
  }

  static install(): void {
    FakeSocket.all = [];
    vi.stubGlobal("WebSocket", FakeSocket);
  }

  onopen: (() => void) | null = null;
  onmessage: ((msg: { data: string }) => void) | null = null;
  onclose: ((close: { code: number }) => void) | null = null;
  closed = false;

  constructor(readonly url: string) {
    FakeSocket.all.push(this);
  }

  close(): void {
    this.closed = true;
  }

  open(): void {
    act(() => this.onopen?.());
  }

  send(...messages: object[]): void {
    act(() => messages.forEach((m) => this.onmessage?.({ data: JSON.stringify(m) })));
  }

  drop(code = 1006): void {
    act(() => this.onclose?.({ code }));
  }
}

export function batch(events: object[], seq: number, omitted = 0): object {
  return { type: "batch", seq, events, omitted };
}
