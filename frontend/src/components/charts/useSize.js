import { useLayoutEffect, useState } from "react";

/** Width and height of an element (integer px), kept current with a ResizeObserver. */
export function useSize(ref) {
  const [size, setSize] = useState({ width: 0, height: 0 });
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return undefined;
    const read = (r) => setSize((s) => (s.width === Math.floor(r.width) && s.height === Math.floor(r.height) ? s : { width: Math.floor(r.width), height: Math.floor(r.height) }));
    const ro = new ResizeObserver(([e]) => read(e.contentRect));
    ro.observe(el);
    read(el.getBoundingClientRect());
    return () => ro.disconnect();
  }, [ref]);
  return size;
}
