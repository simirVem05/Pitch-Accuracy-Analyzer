import { useSyncExternalStore } from "react";

// A tiny external store for values that change many times per second (the playhead, the hovered time). Only the
// small components that subscribe re-render, so a 60 fps cursor never re-renders hundreds of note shapes.

export function createStore(initial) {
  let value = initial;
  const listeners = new Set();
  return {
    get: () => value,
    set(next) {
      if (Object.is(next, value)) return;
      value = next;
      listeners.forEach((l) => l(value));
    },
    subscribe(l) {
      listeners.add(l);
      return () => listeners.delete(l);
    },
  };
}

export function useStore(store) {
  return useSyncExternalStore(store.subscribe, store.get, store.get);
}

/** Subscribe to a derived primitive (e.g. "is this row the active note?"): re-renders only when it changes. */
export function useStoreSelector(store, selector) {
  const get = () => selector(store.get());
  return useSyncExternalStore(store.subscribe, get, get);
}
