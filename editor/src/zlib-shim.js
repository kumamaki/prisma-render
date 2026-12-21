// Browser stand-in for node:zlib. scene_pack.mjs only needs deflateSync for its
// Node PNG writer, which the editor never calls in the browser.
export function deflateSync() {
  throw new Error('deflateSync is not available in the browser editor');
}
