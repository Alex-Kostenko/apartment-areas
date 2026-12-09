import type { PreviewResponse } from "@/app/actions";
import EnginePicker from "./EnginePicker";
import type { Params, WithText } from "../types";

interface ParamsFormProps extends WithText {
  params: Params;
  onChange: (patch: Partial<Params>) => void;
  preview: PreviewResponse;
}

export default function ParamsForm({ params, onChange, preview, text }: ParamsFormProps) {
  return (
    <div className="grid">
      <EnginePicker engine={params.engine} onChange={(engine) => onChange({ engine })} text={text} />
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
    </div>
  );
}
