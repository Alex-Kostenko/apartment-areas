"use client";

import { useRef, useState } from "react";
import { fmt } from "@/lib/i18n/locales";
import type { Region } from "@/lib/types";
import type { WithText } from "../types";

interface RegionPickerProps extends WithText {
  image: string;
  regions: Region[];
  onChange: (regions: Region[]) => void;
}

const MIN_SIDE = 0.02;

export default function RegionPicker({ image, regions, onChange, text }: RegionPickerProps) {
  const [draft, setDraft] = useState<Region | null>(null);
  const box = useRef<HTMLDivElement>(null);
  const start = useRef<{ x: number; y: number } | null>(null);

  function pos(e: React.PointerEvent) {
    const r = box.current!.getBoundingClientRect();
    return {
      x: Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)),
      y: Math.min(1, Math.max(0, (e.clientY - r.top) / r.height)),
    };
  }
  function down(e: React.PointerEvent) {
    (e.target as Element).setPointerCapture?.(e.pointerId);
    start.current = pos(e);
    setDraft({ ...start.current, w: 0, h: 0 });
  }
  function move(e: React.PointerEvent) {
    if (!start.current) return;
    const p = pos(e);
    const s = start.current;
    setDraft({ x: Math.min(s.x, p.x), y: Math.min(s.y, p.y), w: Math.abs(p.x - s.x), h: Math.abs(p.y - s.y) });
  }
  function up() {
    if (draft && draft.w > MIN_SIDE && draft.h > MIN_SIDE) onChange([...regions, draft]);
    setDraft(null);
    start.current = null;
  }

  return (
    <>
      <div className="preview" ref={box} onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={up}>
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={image} alt={text.previewAlt} draggable={false} />
        {[...regions, ...(draft ? [draft] : [])].map((r, i) => (
          <div
            key={i}
            className={"sel" + (i >= regions.length ? " draft" : "")}
            style={{ left: `${r.x * 100}%`, top: `${r.y * 100}%`, width: `${r.w * 100}%`, height: `${r.h * 100}%` }}
          >
            <b>{i + 1}</b>
          </div>
        ))}
      </div>
      {regions.length > 0 && (
        <div className="chips">
          {regions.map((_, i) => (
            <button key={i} className="chip" onClick={() => onChange(regions.filter((_, j) => j !== i))}>
              {fmt(text.regionN, { n: i + 1 })} ✕
            </button>
          ))}
          <button className="chip ghost" onClick={() => onChange([])}>
            {text.reset}
          </button>
        </div>
      )}
    </>
  );
}
