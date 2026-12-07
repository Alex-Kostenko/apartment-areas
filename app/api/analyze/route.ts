import { analyzeAction } from "@/app/actions";
import { pickLocale } from "@/lib/i18n/locales";

export const maxDuration = 300;
export const runtime = "nodejs";

/**
 * Same analysis for scripts:
 * curl -F file=@plan.pdf -F locale=en -F regions='[{"x":0.45,"y":0.05,"w":0.4,"h":0.42}]' http://localhost:3000/api/analyze
 * Messages follow the `locale` field, or Accept-Language when it is absent.
 */
export async function POST(req: Request) {
  const fd = await req.formData();
  if (!fd.has("locale")) fd.set("locale", pickLocale(req.headers.get("accept-language")));
  const res = await analyzeAction(fd);
  return Response.json(res, { status: res.ok ? 200 : 400 });
}
