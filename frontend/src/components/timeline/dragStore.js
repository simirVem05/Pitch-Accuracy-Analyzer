import { createStore } from "../../lib/store.js";

// Live drag band, shared by all lanes while a selection is being drawn (committed to context on release).
export const dragStore = createStore(null);
