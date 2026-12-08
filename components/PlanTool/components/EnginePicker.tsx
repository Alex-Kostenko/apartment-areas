import type { Engine } from "@/lib/engine";
import type { WithText } from "../types";

interface EnginePickerProps extends WithText {
  engine: Engine;
  onChange: (engine: Engine) => void;
}

/** Segmented switch between the built-in TypeScript analyzer and the Python LSD service. */
export default function EnginePicker({ engine, onChange, text }: EnginePickerProps) {
  return (
    <fieldset className="engine">
      <legend>{text.engine}</legend>
      <div className="seg" role="radiogroup">
        <label className={engine === "ts" ? "on" : undefined}>
          <input type="radio" name="engine" value="ts" checked={engine === "ts"} onChange={() => onChange("ts")} />
          {text.engineTs}
        </label>
        <label className={engine === "python" ? "on" : undefined}>
          <input type="radio" name="engine" value="python" checked={engine === "python"} onChange={() => onChange("python")} />
          {text.enginePython}
        </label>
      </div>
      {engine === "python" && <small>{text.engineHint}</small>}
    </fieldset>
  );
}
