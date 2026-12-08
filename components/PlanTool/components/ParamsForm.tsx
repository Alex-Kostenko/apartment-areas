import { fmt } from "@/lib/i18n/locales";
import type { PreviewResponse } from "@/app/actions";
import EnginePicker from "./EnginePicker";
import type { Params, WithText } from "../types";

interface ParamsFormProps extends WithText {
  params: Params;
  onChange: (patch: Partial<Params>) => void;
  preview: PreviewResponse;
}

export default function ParamsForm({ params, onChange, preview, text }: ParamsFormProps) {
  const scaleHint =
    preview.kind === "pdf" && preview.pageMm
      ? fmt(text.scalePdfHint, { w: preview.pageMm.w.toFixed(0), h: preview.pageMm.h.toFixed(0) })
      : text.scaleTextHint;
  return (
    <div className="grid">
      <EnginePicker engine={params.engine} onChange={(engine) => onChange({ engine })} text={text} />
      <label>
        {text.paperScale}
        <input value={params.paperScale} onChange={(e) => onChange({ paperScale: e.target.value })} inputMode="numeric" />
        <small>{scaleHint}</small>
      </label>
      {preview.kind === "image" && (
        <label>
          {text.dpi}
          <input
            value={params.dpi}
            onChange={(e) => onChange({ dpi: e.target.value })}
            placeholder={text.dpiPlaceholder}
            inputMode="numeric"
          />
          <small>{text.dpiHint}</small>
        </label>
      )}
      <label>
        {text.opening}
        <input value={params.opening} onChange={(e) => onChange({ opening: e.target.value })} inputMode="decimal" />
        <small>{text.openingHint}</small>
      </label>
      <label>
        {text.keywords}
        <input
          value={params.keywords}
          onChange={(e) => onChange({ keywords: e.target.value })}
          placeholder={text.keywordsPlaceholder}
          dir="ltr"
        />
        <small>{text.keywordsHint}</small>
      </label>
      <label className="check">
        <input type="checkbox" checked={params.ocr} onChange={(e) => onChange({ ocr: e.target.checked })} />
        {text.ocr}
      </label>
    </div>
  );
}
