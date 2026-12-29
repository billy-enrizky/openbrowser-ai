export function projectDisplayLabel(project: string | null | undefined): string {
  const trimmed = (project ?? "").trim().replace(/[\\/]+$/, "");
  if (!trimmed) return "No project";
  const parts = trimmed.split(/[\\/]+/).filter(Boolean);
  return parts[parts.length - 1] ?? trimmed;
}
