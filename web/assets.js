// Standalone copies embed data URLs. The served workbench and study harness
// resolve the same asset names relative to this module.
export async function loadAsset(path) {
  const embedded = globalThis.document?.getElementById("asset/" + path);
  const source = embedded?.textContent ?? new URL("../" + path, import.meta.url);
  const response = await fetch(source);
  if (!response.ok) throw Error("Could not load " + path + " (HTTP " + response.status + ")");
  return response;
}
