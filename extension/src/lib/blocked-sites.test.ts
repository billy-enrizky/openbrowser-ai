import { describe, expect, it } from "vitest";
import { DEFAULT_BLOCKED_SITES, isBlockedAddress, normalizeBlockedSite, savedBlockedSites, sitesAfterAdding } from "./blocked-sites";

describe("isBlockedAddress", () => {
  const list = ["paypal.com", "accounts.google.com"];

  it("blocks the site and everything below it", () => {
    expect(isBlockedAddress("https://paypal.com/", list)).toBe(true);
    expect(isBlockedAddress("https://www.paypal.com/signin?next=1", list)).toBe(true);
    expect(isBlockedAddress("https://a.b.paypal.com/x", list)).toBe(true);
  });

  it("does not block a site that only ends with the same letters", () => {
    expect(isBlockedAddress("https://notpaypal.com/", list)).toBe(false);
    expect(isBlockedAddress("https://paypal.com.evil.example/", list)).toBe(false);
  });

  it("does not block the parent of a listed page", () => {
    expect(isBlockedAddress("https://google.com/", list)).toBe(false);
    expect(isBlockedAddress("https://mail.google.com/", list)).toBe(false);
    expect(isBlockedAddress("https://accounts.google.com/signin", list)).toBe(true);
  });

  it("ignores letter case, the port, a user name and a dot at the end of the host", () => {
    expect(isBlockedAddress("HTTPS://WWW.PayPal.COM:8443/", list)).toBe(true);
    expect(isBlockedAddress("https://user:pass@paypal.com/", list)).toBe(true);
    expect(isBlockedAddress("https://paypal.com./", list)).toBe(true);
  });

  it("looks at the real host of an address that tries to hide it", () => {
    expect(isBlockedAddress("https://paypal.com@evil.example/", list)).toBe(false);
    expect(isBlockedAddress("https://evil.example/?u=paypal.com", list)).toBe(false);
  });

  it("leaves pages that are not http or https alone", () => {
    expect(isBlockedAddress("chrome://settings", list)).toBe(false);
    expect(isBlockedAddress("", list)).toBe(false);
    expect(isBlockedAddress("not an address", list)).toBe(false);
  });

  it("blocks nothing for an empty list", () => {
    expect(isBlockedAddress("https://paypal.com/", [])).toBe(false);
  });
});

describe("normalizeBlockedSite", () => {
  it("turns what a person types into a site name", () => {
    expect(normalizeBlockedSite("PayPal.com")).toBe("paypal.com");
    expect(normalizeBlockedSite("https://www.paypal.com/signin")).toBe("paypal.com");
    expect(normalizeBlockedSite("  *.chase.com ")).toBe("chase.com");
    expect(normalizeBlockedSite("localhost")).toBe("localhost");
  });

  it("refuses what is not a site", () => {
    expect(normalizeBlockedSite("")).toBeNull();
    expect(normalizeBlockedSite("two words.com")).toBeNull();
    expect(normalizeBlockedSite("nodot")).toBeNull();
    expect(normalizeBlockedSite("chrome://settings")).toBeNull();
    expect(normalizeBlockedSite("a".repeat(254) + ".com")).toBeNull();
  });
});

describe("sitesAfterAdding", () => {
  it("adds one site once and keeps the order", () => {
    expect(sitesAfterAdding(["a.com"], "b.com")).toEqual({ sites: ["a.com", "b.com"] });
    expect(sitesAfterAdding(["a.com"], "www.a.com")).toEqual({ sites: ["a.com"], note: "a.com is on the list already." });
  });

  it("explains a site it cannot add", () => {
    expect(sitesAfterAdding(["a.com"], "two words")).toEqual({
      sites: ["a.com"],
      note: "Write the name of a site, such as example.com.",
    });
  });
});

describe("DEFAULT_BLOCKED_SITES", () => {
  it("holds only sites in plain site form, once each", () => {
    for (const site of DEFAULT_BLOCKED_SITES) expect(normalizeBlockedSite(site)).toBe(site);
    expect(new Set(DEFAULT_BLOCKED_SITES).size).toBe(DEFAULT_BLOCKED_SITES.length);
  });

  it("covers password managers, sign-in pages, banks, payments and crypto, and leaves mail and chat alone", () => {
    for (const site of ["1password.com", "bitwarden.com", "accounts.google.com", "login.microsoftonline.com", "paypal.com", "chase.com", "coinbase.com"]) {
      expect(DEFAULT_BLOCKED_SITES).toContain(site);
    }
    for (const address of ["https://mail.google.com/", "https://outlook.live.com/", "https://app.slack.com/", "https://web.whatsapp.com/"]) {
      expect(isBlockedAddress(address, DEFAULT_BLOCKED_SITES)).toBe(false);
    }
  });
});

describe("savedBlockedSites", () => {
  it("gives the defaults when nothing was saved", () => {
    for (const saved of [undefined, null, "paypal.com", 7, { 0: "paypal.com" }]) {
      expect(savedBlockedSites(saved)).toEqual([...DEFAULT_BLOCKED_SITES]);
    }
  });

  it("keeps an empty list empty, because the person removed every site on purpose", () => {
    expect(savedBlockedSites([])).toEqual([]);
  });

  it("gives the defaults when a saved list holds nothing that is a site, so damage never opens every site", () => {
    // Bug path from the BlockedSitesList model: storage holds only entries that are not sites.
    for (const saved of [["not a site"], [123, null], [""], ["ftp://paypal.com"], [{}]]) {
      expect(savedBlockedSites(saved)).toEqual([...DEFAULT_BLOCKED_SITES]);
    }
  });

  it("keeps the valid sites of a list and drops the entries that are not sites, once each", () => {
    expect(savedBlockedSites(["nope nope", "https://www.PayPal.com/login", "paypal.com", 5, "example.org"])).toEqual(["paypal.com", "example.org"]);
  });

  it("holds at most 500 sites", () => {
    const many = Array.from({ length: 600 }, (_, index) => `site${index}.example`);
    expect(savedBlockedSites(many)).toHaveLength(500);
  });
});
