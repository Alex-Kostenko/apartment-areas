import assert from "node:assert/strict";
import { test } from "node:test";
import { LOCALES, dirOf, fmt, hasLocale, pickLocale } from "../lib/i18n/locales";
import { en as msgEn } from "../lib/i18n/msg/en";
import { he as msgHe } from "../lib/i18n/msg/he";
import { tr } from "../lib/i18n/msg";
import { uk as msgUk } from "../lib/i18n/msg/uk";
import { en as uiEn } from "../lib/i18n/ui/en";
import { he as uiHe } from "../lib/i18n/ui/he";
import { getUi, ui } from "../lib/i18n/ui";
import { uk as uiUk } from "../lib/i18n/ui/uk";

const placeholders = (s: string) => [...s.matchAll(/\{(\w+)\}/g)].map((m) => m[1]).sort();

function checkParity(name: string, reference: Record<string, string>, other: Record<string, string>) {
  assert.deepEqual(Object.keys(other).sort(), Object.keys(reference).sort(), `${name}: keys differ`);
  for (const [key, text] of Object.entries(reference)) {
    assert.ok(other[key].trim().length > 0, `${name}.${key} is empty`);
    assert.deepEqual(placeholders(other[key]), placeholders(text), `${name}.${key}: placeholders differ`);
  }
}

test("analyzer messages: same keys and placeholders in every language", () => {
  checkParity("msg.en", msgUk, msgEn);
  checkParity("msg.he", msgUk, msgHe);
});

test("UI texts: same keys and placeholders in every language", () => {
  checkParity("ui.en", uiUk, uiEn);
  checkParity("ui.he", uiUk, uiHe);
});

test("Hebrew texts are actually Hebrew, English texts are not Cyrillic", () => {
  for (const [k, v] of Object.entries(uiHe)) if (/[а-яіїєґ]/i.test(v)) assert.fail(`ui.he.${k} has Cyrillic`);
  for (const [k, v] of Object.entries(msgHe)) if (/[а-яіїєґ]/i.test(v)) assert.fail(`msg.he.${k} has Cyrillic`);
  for (const [k, v] of Object.entries(uiEn)) if (/[а-яіїєґ]/i.test(v)) assert.fail(`ui.en.${k} has Cyrillic`);
  for (const [k, v] of Object.entries(msgEn)) if (/[а-яіїєґ]/i.test(v)) assert.fail(`msg.en.${k} has Cyrillic`);
});

test("only Hebrew is right-to-left", () => {
  assert.deepEqual(LOCALES.filter((l) => dirOf(l) === "rtl"), ["he"]);
});

test("hasLocale accepts only supported locales", () => {
  assert.ok(hasLocale("he") && hasLocale("en") && hasLocale("uk"));
  assert.ok(!hasLocale("fr") && !hasLocale("") && !hasLocale(undefined) && !hasLocale("__proto__"));
});

test("pickLocale follows Accept-Language with q weights", () => {
  assert.equal(pickLocale("he-IL,he;q=0.9,en;q=0.8"), "he");
  assert.equal(pickLocale("iw"), "he");
  assert.equal(pickLocale("fr;q=0.9, uk;q=0.8, en;q=0.5"), "uk");
  assert.equal(pickLocale("en;q=0.3, he;q=0.9"), "he");
  assert.equal(pickLocale("de-DE"), "en");
  assert.equal(pickLocale(null), "en");
});

test("fmt substitutes known placeholders and keeps unknown ones", () => {
  assert.equal(fmt("{a} + {b} = {c}", { a: 1, b: "2" }), "1 + 2 = {c}");
  assert.equal(fmt("no params"), "no params");
});

test("tr and ui resolve per locale", () => {
  assert.equal(ui("en", "errTooBig", { mb: 50 }), "File is too large (max 50 MB).");
  assert.match(ui("he", "errTooBig", { mb: 50 }), /50/);
  assert.equal(getUi("uk"), uiUk);
  assert.match(tr("en", "warnNoApartments"), /apartment/i);
  assert.match(tr("he", "warnNoApartments"), /[֐-׿]/);
});
