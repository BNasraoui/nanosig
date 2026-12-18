/**
 * Zero-dependency WebAssembly loader for NanoSig-Sub1MB (871 KB raw / 796 KB Brotli).
 * Works identically in browsers, Chrome/Brave extensions (MV3), Node.js, Deno, and Workers.
 *
 * Output is a 256-d unit-normalized style embedding with 3 interpretable subspaces:
 *   - full       (0..256): Balanced all-purpose style (STEB #5 Definitional / #9 Operational)
 *   - discourse  (0..85) : LUSR subspace (AI-text / discourse / domain style)
 *   - register  (85..170): StyleDistance subspace (formality / register / content-independent)
 *   - author   (170..256): LUAR+STAR subspace (authorship / idiolect matching)
 */

const SUBSPACES = {
  full: [0, 256],
  discourse: [0, 85],
  register: [85, 170],
  author: [170, 256],
};

function normalize(vec) {
  let sq = 0;
  for (let i = 0; i < vec.length; i++) sq += vec[i] * vec[i];
  const norm = Math.sqrt(sq);
  if (norm > 1e-8) {
    const inv = 1 / norm;
    for (let i = 0; i < vec.length; i++) vec[i] *= inv;
  }
  return vec;
}

export function cosine(a, b) {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 1e-12 ? dot / denom : 0;
}

export function createSub1MB(wasmBytes) {
  const mod = wasmBytes instanceof WebAssembly.Module
    ? wasmBytes
    : new WebAssembly.Module(wasmBytes);
  const inst = new WebAssembly.Instance(mod, {});
  const { memory, input_ptr, max_input_bytes, embed_doc } = inst.exports;
  const encoder = new TextEncoder();
  const maxBytes = max_input_bytes();

  function embed(text, { subspace = 'full' } = {}) {
    const u8 = encoder.encode(String(text ?? ''));
    const n = Math.min(u8.length, maxBytes);
    new Uint8Array(memory.buffer, input_ptr(), n).set(u8.subarray(0, n));
    const ptr = embed_doc(n);
    const full = new Float32Array(memory.buffer.slice(ptr, ptr + 256 * 4));
    const [start, end] = SUBSPACES[subspace] ?? SUBSPACES.full;
    if (start === 0 && end === 256) return full;
    return normalize(full.slice(start, end));
  }

  function embedCollection(posts, { subspace = 'full' } = {}) {
    const clean = posts.filter((p) => typeof p === 'string' && p.trim().length > 0);
    const [start, end] = SUBSPACES[subspace] ?? SUBSPACES.full;
    const dim = end - start;
    const sum = new Float32Array(dim);
    if (clean.length === 0) return sum;
    for (const post of clean) {
      const v = embed(post, { subspace });
      for (let i = 0; i < dim; i++) sum[i] += v[i];
    }
    return normalize(sum);
  }

  return { embed, embedCollection, cosine, subspaces: SUBSPACES };
}

export async function loadSub1MB(source) {
  const bytes = source instanceof Uint8Array || source instanceof ArrayBuffer
    ? source
    : new Uint8Array(await (await fetch(source)).arrayBuffer());
  return createSub1MB(bytes);
}
