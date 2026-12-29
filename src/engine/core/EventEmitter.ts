export type EventListener<Payload> = (payload: Payload) => void;

/**
 * Strongly typed lightweight event emitter used throughout the decoupled engine core.
 */
export class EventEmitter<TEvents extends Record<string, unknown>> {
  private readonly listeners = new Map<keyof TEvents, Set<EventListener<unknown>>>();

  public on<K extends keyof TEvents>(event: K, listener: EventListener<TEvents[K]>): () => void {
    let set = this.listeners.get(event);
    if (!set) {
      set = new Set();
      this.listeners.set(event, set);
    }
    set.add(listener as EventListener<unknown>);
    return () => this.off(event, listener);
  }

  public off<K extends keyof TEvents>(event: K, listener: EventListener<TEvents[K]>): void {
    const set = this.listeners.get(event);
    if (!set) return;
    set.delete(listener as EventListener<unknown>);
    if (set.size === 0) {
      this.listeners.delete(event);
    }
  }

  public emit<K extends keyof TEvents>(event: K, payload: TEvents[K]): void {
    const set = this.listeners.get(event);
    if (!set || set.size === 0) return;
    for (const listener of set) {
      (listener as EventListener<TEvents[K]>)(payload);
    }
  }

  public clear(): void {
    this.listeners.clear();
  }
}
