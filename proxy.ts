import { NextResponse, type NextRequest } from "next/server";
import { LOCALES, pickLocale } from "@/lib/i18n/locales";

/** Адреси без префікса мови отримують його за Accept-Language. */
export function proxy(request: NextRequest) {
  const { pathname } = request.nextUrl;
  const hasLocale = LOCALES.some((l) => pathname === `/${l}` || pathname.startsWith(`/${l}/`));
  if (hasLocale) return;

  const url = request.nextUrl.clone();
  url.pathname = `/${pickLocale(request.headers.get("accept-language"))}${pathname === "/" ? "" : pathname}`;
  return NextResponse.redirect(url);
}

export const config = {
  // не чіпаємо _next, API та файли зі розширенням (favicon тощо)
  matcher: ["/((?!_next|api|.*\\..*).*)"],
};
