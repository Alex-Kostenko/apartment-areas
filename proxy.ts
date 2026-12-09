import { NextResponse, type NextRequest } from "next/server";
import { LOCALES, pickLocale } from "@/lib/i18n/locales";

/** Paths without a language prefix get one from Accept-Language. */
export function proxy(request: NextRequest) {
  const { pathname } = request.nextUrl;
  const hasLocale = LOCALES.some((l) => pathname === `/${l}` || pathname.startsWith(`/${l}/`));
  if (hasLocale) return;

  const url = request.nextUrl.clone();
  url.pathname = `/${pickLocale(request.headers.get("accept-language"))}${pathname === "/" ? "" : pathname}`;
  return NextResponse.redirect(url);
}

export const config = {
  // leave _next, the API and files with an extension (favicon etc.) alone
  matcher: ["/((?!_next|api|.*\\..*).*)"],
};
