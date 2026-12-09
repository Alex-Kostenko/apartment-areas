"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { WithText } from "../types";

interface ImageViewerProps extends WithText {
  src: string;
  alt: string;
  onClose: () => void;
}

interface View {
  s: number; // scale relative to the image's natural size
  x: number; // translate, px
  y: number;
}

const STEP_PCT = 10; // +/− buttons change the zoom by this many percentage points
const MIN_PCT = 10;
const MAX_PCT = 200; // 100% = image fitted to the screen

/** Full-screen image viewer: wheel/pinch zooms at the cursor, drag pans, +/− buttons and keys. */
export default function ImageViewer({ src, alt, onClose, text }: ImageViewerProps) {
  const stageRef = useRef<HTMLDivElement>(null);
  const imgRef = useRef<HTMLImageElement>(null);
  const [view, setView] = useState<View | null>(null);
  const [fit, setFit] = useState(1);
  const drag = useRef<{ id: number; px: number; py: number } | null>(null);
  const [dragging, setDragging] = useState(false);

  const fitView = useCallback(() => {
    const img = imgRef.current;
    const stage = stageRef.current;
    if (!img || !stage || !img.naturalWidth) return;
    const { clientWidth: w, clientHeight: h } = stage;
    const s = Math.min(w / img.naturalWidth, h / img.naturalHeight) * 0.95;
    setFit(s);
    setView({ s, x: (w - img.naturalWidth * s) / 2, y: (h - img.naturalHeight * s) / 2 });
  }, []);

  /** Keeps the image on screen: smaller than the stage → stays fully inside; larger → its edges can't come inside. */
  const clamp = useCallback((v: View): View => {
    const img = imgRef.current;
    const stage = stageRef.current;
    if (!img || !stage) return v;
    const free = (size: number, natural: number) => size - natural * v.s; // < 0 when the image overflows
    const fx = free(stage.clientWidth, img.naturalWidth);
    const fy = free(stage.clientHeight, img.naturalHeight);
    const lim = (t: number, f: number) => Math.min(Math.max(t, Math.min(0, f)), Math.max(0, f));
    return { s: v.s, x: lim(v.x, fx), y: lim(v.y, fy) };
  }, []);

  /** Sets the zoom (in % of the fitted size, clamped) keeping the point (cx, cy) in place; default = stage centre. */
  const zoomTo = useCallback(
    (nextPct: (pct: number) => number, cx?: number, cy?: number) => {
      setView((v) => {
        if (!v) return v;
        const stage = stageRef.current;
        const px = cx ?? (stage ? stage.clientWidth / 2 : 0);
        const py = cy ?? (stage ? stage.clientHeight / 2 : 0);
        const pct = Math.min(Math.max(nextPct((v.s / fit) * 100), MIN_PCT), MAX_PCT);
        const s = (fit * pct) / 100;
        const k = s / v.s;
        return clamp({ s, x: px - (px - v.x) * k, y: py - (py - v.y) * k });
      });
    },
    [fit, clamp],
  );
  const zoomAt = useCallback(
    (factor: number, cx?: number, cy?: number) => zoomTo((p) => p * factor, cx, cy),
    [zoomTo],
  );
  const zoomBy = useCallback((points: number) => zoomTo((p) => Math.round(p) + points), [zoomTo]);

  // A cached data URL may already be decoded before onLoad is attached.
  useEffect(() => {
    if (imgRef.current?.complete) fitView();
  }, [fitView]);

  // Wheel needs a non-passive listener so the page doesn't scroll.
  useEffect(() => {
    const stage = stageRef.current;
    if (!stage) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const r = stage.getBoundingClientRect();
      const delta = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY;
      zoomAt(Math.exp(-delta * (e.ctrlKey ? 0.01 : 0.0015)), e.clientX - r.left, e.clientY - r.top);
    };
    stage.addEventListener("wheel", onWheel, { passive: false });
    return () => stage.removeEventListener("wheel", onWheel);
  }, [zoomAt]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
      else if (e.key === "+" || e.key === "=") zoomBy(STEP_PCT);
      else if (e.key === "-" || e.key === "_") zoomBy(-STEP_PCT);
      else if (e.key === "0") fitView();
    };
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    window.addEventListener("keydown", onKey);
    window.addEventListener("resize", fitView);
    return () => {
      document.body.style.overflow = prevOverflow;
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("resize", fitView);
    };
  }, [onClose, zoomBy, fitView]);

  const onPointerDown = (e: React.PointerEvent) => {
    if (e.button !== 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    drag.current = { id: e.pointerId, px: e.clientX, py: e.clientY };
    setDragging(true);
  };
  const onPointerMove = (e: React.PointerEvent) => {
    const d = drag.current;
    if (!d || d.id !== e.pointerId) return;
    const dx = e.clientX - d.px;
    const dy = e.clientY - d.py;
    d.px = e.clientX;
    d.py = e.clientY;
    setView((v) => (v ? clamp({ ...v, x: v.x + dx, y: v.y + dy }) : v));
  };
  const endDrag = (e: React.PointerEvent) => {
    if (drag.current?.id !== e.pointerId) return;
    drag.current = null;
    setDragging(false);
  };

  const pct = view ? Math.round((view.s / fit) * 100) : 100;

  return (
    <div className="viewer" role="dialog" aria-modal="true" aria-label={alt}>
      <div className="viewer-bar">
        <button type="button" onClick={() => zoomBy(-STEP_PCT)} aria-label={text.zoomOut} title={text.zoomOut}>
          −
        </button>
        <span className="viewer-pct">{pct}%</span>
        <button type="button" onClick={() => zoomBy(STEP_PCT)} aria-label={text.zoomIn} title={text.zoomIn}>
          +
        </button>
        <button type="button" onClick={fitView} title={text.zoomFit}>
          {text.zoomFit}
        </button>
        <span className="viewer-hint">{text.viewerHint}</span>
        <button type="button" onClick={onClose} aria-label={text.close} title={text.close}>
          ✕
        </button>
      </div>
      <div
        ref={stageRef}
        className={`viewer-stage${dragging ? " dragging" : ""}`}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
        onDoubleClick={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          zoomAt(2, e.clientX - r.left, e.clientY - r.top);
        }}
      >
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          ref={imgRef}
          src={src}
          alt={alt}
          draggable={false}
          onLoad={fitView}
          style={{
            visibility: view ? "visible" : "hidden",
            transform: view ? `translate(${view.x}px, ${view.y}px) scale(${view.s})` : undefined,
          }}
        />
      </div>
    </div>
  );
}
