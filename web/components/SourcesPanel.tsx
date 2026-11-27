import { artefactUrl } from "@/lib/api";
import type { Source } from "@/lib/types";
import TypeBadge from "./TypeBadge";

export default function SourcesPanel({ sources }: { sources: Source[] }) {
  return (
    <aside className="rounded-xl border border-stone-200 bg-white p-4 shadow-sm">
      <h2 className="mb-1 text-sm font-semibold text-stone-800">Sources</h2>
      <p className="mb-3 text-xs text-stone-500">Every unit retrieved for this answer. The cited one is marked.</p>
      {sources.length === 0 ? (
        <p className="text-sm text-stone-500">Nothing retrieved yet.</p>
      ) : (
        <ol className="flex flex-col gap-2">
          {sources.map((s) => (
            <li
              key={s.unit_id}
              className={`rounded-lg border p-2.5 text-sm ${
                s.cited ? "border-stone-900 bg-stone-50 ring-1 ring-stone-900" : "border-stone-200"
              }`}
            >
              <div className="flex items-center gap-2">
                <span className="w-4 text-xs text-stone-400">{s.rank}</span>
                <TypeBadge type={s.type} />
                {s.cited && (
                  <span className="rounded bg-stone-900 px-1.5 py-0.5 text-[10px] font-semibold uppercase text-white">
                    cited
                  </span>
                )}
                <span className="ml-auto font-mono text-xs text-stone-500">score {s.score.toFixed(3)}</span>
              </div>
              <p className="mt-1 font-mono text-xs text-stone-700">{s.citation.label}</p>
              <div className="mt-1 flex gap-2">
                {s.type === "figure" && (
                  // eslint-disable-next-line @next/next/no-img-element
                  <img
                    src={artefactUrl(`/artefact/${s.unit_id}`)}
                    alt=""
                    className="h-14 w-14 flex-none rounded border border-stone-200 object-cover"
                  />
                )}
                <p className="line-clamp-3 text-xs text-stone-600">{s.preview}</p>
              </div>
            </li>
          ))}
        </ol>
      )}
    </aside>
  );
}
