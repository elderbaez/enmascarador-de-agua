export async function hasGpu(): Promise<boolean> {
  try {
    return !!(await (navigator as { gpu?: { requestAdapter(): Promise<unknown> } }).gpu?.requestAdapter());
  } catch {
    return false;
  }
}
