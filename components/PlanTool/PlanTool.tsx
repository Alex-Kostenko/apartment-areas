"use client";

import { useState, useTransition } from "react";
import { analyzeAction, previewAction, type AnalyzeResponse, type PreviewResponse } from "@/app/actions";
import type { Region } from "@/lib/types";
import ParamsForm from "./components/ParamsForm";
import RegionPicker from "./components/RegionPicker";
import ResultsView from "./components/ResultsView";
import { DEFAULT_PARAMS, type Params, type WithLocale } from "./types";

type Phase = "idle" | "preview" | "analyze";

export default function PlanTool({ locale, text }: WithLocale) {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<PreviewResponse | null>(null);
  const [regions, setRegions] = useState<Region[]>([]);
  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const [params, setParams] = useState<Params>(DEFAULT_PARAMS);
  const [busy, startTransition] = useTransition();
  const [phase, setPhase] = useState<Phase>("idle");

  function onFile(f: File | null) {
    setFile(f);
    setPreview(null);
    setRegions([]);
    setResult(null);
    if (!f) return;
    setPhase("preview");
    const fd = new FormData();
    fd.set("file", f);
    fd.set("locale", locale);
    startTransition(async () => {
      setPreview(await previewAction(fd));
      setPhase("idle");
    });
  }

  function run() {
    if (!file) return;
    const fd = new FormData();
    fd.set("file", file);
    fd.set("locale", locale);
    fd.set("regions", JSON.stringify(regions));
    fd.set("paperScale", params.paperScale);
    fd.set("dpi", params.dpi);
    fd.set("maxOpeningM", params.opening);
    fd.set("ocr", params.ocr ? "on" : "off");
    fd.set("commonKeywords", params.keywords);
    fd.set("engine", params.engine);
    setPhase("analyze");
    setResult(null);
    startTransition(async () => {
      setResult(await analyzeAction(fd));
      setPhase("idle");
    });
  }

  return (
    <div className="stack">
      <section className="card">
        <h2>{text.step1}</h2>
        <label className="drop">
          <input type="file" accept=".pdf,image/png,image/jpeg,image/webp,image/tiff" onChange={(e) => onFile(e.target.files?.[0] ?? null)} />
          <span>{file ? file.name : text.pickFile}</span>
        </label>
        {phase === "preview" && <p className="muted">{text.preparingPreview}</p>}
        {preview && !preview.ok && <p className="err">{preview.error}</p>}
      </section>

      {preview?.ok && preview.image && (
        <section className="card">
          <h2>{text.step2}</h2>
          <p className="muted">{text.step2Hint}</p>
          <RegionPicker image={preview.image} regions={regions} onChange={setRegions} text={text} />
        </section>
      )}

      {preview?.ok && (
        <section className="card">
          <h2>{text.step3}</h2>
          <ParamsForm params={params} onChange={(patch) => setParams((p) => ({ ...p, ...patch }))} preview={preview} text={text} />
          <button className="primary" disabled={busy} onClick={run}>
            {phase === "analyze" ? text.analyzing : text.run}
          </button>
        </section>
      )}

      {result && !result.ok && <p className="err card">{result.error}</p>}
      {result?.ok && result.plans && <ResultsView res={result} text={text} />}
    </div>
  );
}
