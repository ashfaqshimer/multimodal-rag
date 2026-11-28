import type { UnitType } from "@/lib/types";

const STYLES: Record<UnitType | "refusal", string> = {
  figure: "bg-violet-100 text-violet-800 ring-violet-200",
  table: "bg-sky-100 text-sky-800 ring-sky-200",
  text: "bg-stone-100 text-stone-700 ring-stone-200",
  refusal: "bg-amber-50 text-amber-800 ring-amber-200",
};

export default function TypeBadge({ type }: { type: UnitType | "refusal" }) {
  return (
    <span className={`inline-flex items-center rounded px-1.5 py-0.5 text-[11px] font-semibold uppercase tracking-wide ring-1 ${STYLES[type]}`}>
      {type}
    </span>
  );
}
