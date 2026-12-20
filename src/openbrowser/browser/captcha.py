"""Detect common CAPTCHA widgets and report a typed challenge state.

Detection only. Solving stays with a human or a provider the user chooses.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import parse_qs, urlparse

CAPTCHA_STATES = frozenset({"absent", "needs_human", "solved"})

CAPTCHA_PROBE_JS = """(() => {
  const bodyText = (document.body && document.body.innerText ? document.body.innerText : '').slice(0, 20000);
  const roots = [document];
  const collectShadowRoots = (root) => {
    for (const element of root.querySelectorAll('*')) {
      if (element.shadowRoot && roots.length < 128) {
        roots.push(element.shadowRoot);
        collectShadowRoots(element.shadowRoot);
      }
    }
  };
  collectShadowRoots(document);
  const queryAll = (selector) => roots.flatMap((root) => Array.from(root.querySelectorAll(selector)));
  const queryOne = (selector) => {
    for (const root of roots) {
      const found = root.querySelector(selector);
      if (found) return found;
    }
    return null;
  };
  const has = (selector) => Boolean(queryOne(selector));
  const fieldsByName = (name) => Array.from(
    queryAll('textarea[name], input[name]')
  ).filter((field) => field.getAttribute('name') === name);
  const cookieValue = (name) => {
    const prefix = name + '=';
    return document.cookie.split(';').some((part) => {
      const item = part.trim();
      return item.startsWith(prefix) && item.slice(prefix.length).length > 0;
    });
  };
  const token = (names) => names.some((name) => fieldsByName(name).some(
    (field) => String(field.value || '').trim().length > 0
  ) || cookieValue(name));
  // Provider session cookies are set on normal protected pages. A solution
  // token only counts when it is a form field value.
  const fieldToken = (names) => names.some((name) => fieldsByName(name).some(
    (field) => String(field.value || '').trim().length > 0
  ));
  const allTokens = (names) => names.every((name) => fieldsByName(name).some(
    (field) => String(field.value || '').trim().length > 0
  ));
  const sitekey = (element) => element.getAttribute('data-sitekey') || element.getAttribute('data-site-key') || null;
  const callbackName = (element) => element ? (element.getAttribute('data-callback') || null) : null;
  const frameSitekey = (selector) => {
    const frame = queryOne(selector);
    if (!frame) return null;
    try { return new URL(frame.src).searchParams.get('sitekey'); } catch (error) { return null; }
  };
  const details = [];
  const add = (provider, kind, extra = {}) => details.push({provider, kind, ...extra});
  const tokenFor = (names) => token(names);
  const realWidget = (selector) => Array.from(queryAll(selector)).find(
    (element) => !['SVG', 'IMG', 'PATH', 'USE'].includes(element.tagName)
      && !element.closest('.captcha_icon_src, .captcha_icon, #template, .hidden')
  ) || null;

  const turnstileElements = Array.from(queryAll('.cf-turnstile'));
  if (turnstileElements.length) {
    for (const element of turnstileElements) {
      add('turnstile', element.getAttribute('data-size') === 'invisible' ? 'invisible' : 'managed', {
        sitekey: sitekey(element),
        callback: callbackName(element),
        token_present: tokenFor(['cf-turnstile-response']),
      });
    }
  } else if (has('iframe[src*="challenges.cloudflare.com"]') || has('#cf-challenge-running')) {
    const frame = queryOne('iframe[src*="challenges.cloudflare.com"]');
    add('turnstile', has('#cf-challenge-running') ? 'interstitial' : 'managed', {
      frame_url: frame ? frame.getAttribute('src') : null,
    });
  }

  const recaptchaV2 = Array.from(queryAll('.g-recaptcha'));
  const recaptchaV2Frame = queryOne(
    'iframe[src*="recaptcha/api2/anchor"], iframe[src*="recaptcha/enterprise/anchor"]'
  );
  if (recaptchaV2.length) {
    for (const element of recaptchaV2) {
      add('recaptcha', element.getAttribute('data-size') === 'invisible' ? 'v2_invisible' : 'v2_checkbox', {
        sitekey: sitekey(element),
        callback: callbackName(element),
        token_present: tokenFor(['g-recaptcha-response']),
      });
    }
  } else {
    const v3Script = queryOne('script[src*="recaptcha"][src*="render="]');
    const v3Global = Boolean(globalThis.grecaptcha && typeof globalThis.grecaptcha.execute === 'function');
    if (v3Script || v3Global) {
      const source = v3Script ? v3Script.getAttribute('src') || '' : '';
      const match = source.match(/[?&]render=([^&]+)/);
      const inline = Array.from(document.scripts)
        .filter((script) => !script.getAttribute('src'))
        .map((script) => script.textContent || '')
        .join(' ');
      const actionMatch = inline.match(
        /execute\\s*\\([^)]*\\{[^}]*action\\s*:\\s*['"]([^'"]+)['"]/
      );
      const actionElement = queryOne('[data-action]');
      add('recaptcha', 'v3_score', {
        sitekey: match ? decodeURIComponent(match[1]) : null,
        action: actionMatch ? actionMatch[1] : (actionElement ? actionElement.getAttribute('data-action') : null),
        token_present: tokenFor(['g-recaptcha-response']),
      });
    } else if (recaptchaV2Frame) {
      const frameUrl = recaptchaV2Frame.getAttribute('src') || '';
      add('recaptcha', /(?:[?&])size=invisible(?:&|$)/.test(frameUrl) ? 'v2_invisible' : 'v2_checkbox', {
        frame_url: frameUrl,
      });
    }
  }

  const hcaptchaElements = Array.from(queryAll('.h-captcha'));
  if (hcaptchaElements.length) {
    for (const element of hcaptchaElements) {
      add('hcaptcha', element.getAttribute('data-size') === 'invisible' ? 'invisible' : 'checkbox', {
        sitekey: sitekey(element),
        callback: callbackName(element),
        token_present: tokenFor(['h-captcha-response']),
      });
    }
  } else if (has('iframe[src*="hcaptcha.com"]')) {
    const frame = queryOne('iframe[src*="hcaptcha.com"]');
    add('hcaptcha', 'checkbox', {frame_url: frame ? frame.getAttribute('src') : null});
  }

  const friendlyV2Script = Boolean(queryOne(
    'script[src*="@friendlycaptcha/sdk"], script[src*="frcapi.com/api/v2"], script[src*="friendlycaptcha.com/api/v2"]'
  ));
  const friendlyV1Script = Boolean(queryOne(
    'script[src*="friendly-challenge"], script[src*="api/v1/puzzle"], script[src*="friendlycaptcha.com/api/v1"]'
  ));
  const friendlyV2Frame = queryOne(
    'iframe[src*="frcapi.com/api/v2"], iframe[src*="friendlycaptcha.com/api/v2"]'
  );
  const friendlyV1Frame = queryOne(
    'iframe[src*="api.friendlycaptcha.com/api/v1"], iframe[src*="eu-api.friendlycaptcha.eu/api/v1"]'
  );
  const friendlyV2Token = tokenFor(['frc-captcha-response']);
  const friendlyV1Token = tokenFor(['frc-captcha-solution']);
  const friendlyElements = Array.from(queryAll('.frc-captcha'));
  const friendlyWidgetSitekey = frameSitekey(
    'iframe[src*="frcapi.com/api/v2"], iframe[src*="friendlycaptcha.com/api/v2"], '
    + 'iframe[src*="api.friendlycaptcha.com/api/v1"], iframe[src*="eu-api.friendlycaptcha.eu/api/v1"]'
  );
  const friendlyWidgetKind = friendlyV2Script || friendlyV2Frame
    ? 'v2'
    : friendlyV1Script || friendlyV1Frame
      ? 'v1'
      : 'widget';
  let friendlySolved = friendlyV2Token || friendlyV1Token;
  if (friendlyElements.length) {
    for (const element of friendlyElements) {
      const customField = element.getAttribute('data-solution-field-name');
      const customToken = customField && customField !== '-' ? tokenFor([customField]) : false;
      friendlySolved = friendlySolved || customToken;
      add('friendlycaptcha', friendlyWidgetKind, {
        sitekey: element.getAttribute('data-sitekey') || friendlyWidgetSitekey,
        solution_field: customField && customField !== '-' ? customField : null,
        callback: callbackName(element),
        token_present: customToken || friendlyV2Token || friendlyV1Token,
      });
    }
  } else if (friendlyV2Token || friendlyV1Token || friendlyV2Script || friendlyV1Script ||
             friendlyV2Frame || friendlyV1Frame) {
    const frame = friendlyV2Frame || friendlyV1Frame;
    add('friendlycaptcha', friendlyWidgetKind, {
      frame_url: frame ? frame.getAttribute('src') : null,
      sitekey: friendlyWidgetSitekey,
      token_present: friendlyV2Token || friendlyV1Token,
    });
  }

  const geetestInline = Array.from(document.scripts)
    .filter((script) => !script.getAttribute('src'))
    .map((script) => script.textContent || '')
    .join(' ');
  const geetestMatch = (source, pattern) => {
    const found = String(source || '').match(pattern);
    return found && found[1] ? found[1] : null;
  };
  const geetestParams = {
    gt: geetestMatch(geetestInline, /\\bgt\\s*[:=]\\s*['"]([A-Za-z0-9]{16,64})['"]/),
    challenge: geetestMatch(geetestInline, /\\bchallenge\\s*[:=]\\s*['"]([A-Za-z0-9]{16,64})['"]/),
    captcha_id: geetestMatch(
      geetestInline,
      /\\bcaptcha_?[Ii][Dd]\\s*[:=]\\s*['"]([A-Za-z0-9]{16,64})['"]/
    ),
    api_server: geetestMatch(
      geetestInline,
      /\\b(?:api_server|apiServer|geetestApiServerSubdomain)\\s*[:=]\\s*['"]([^'"]{3,120})['"]/
    ),
  };
  for (const script of Array.from(document.scripts)) {
    const src = script.getAttribute('src') || '';
    if (!src) continue;
    try {
      const url = new URL(src, location.href);
      const gt = url.searchParams.get('gt');
      const challenge = url.searchParams.get('challenge');
      const captchaId = url.searchParams.get('captcha_id') || url.searchParams.get('captchaId');
      if (gt && !geetestParams.gt) geetestParams.gt = gt;
      if (challenge && !geetestParams.challenge) geetestParams.challenge = challenge;
      if (captchaId && !geetestParams.captcha_id) geetestParams.captcha_id = captchaId;
    } catch (error) {}
  }
  const geetestV4Fields = ['lot_number', 'captcha_output', 'pass_token', 'gen_time'];
  const geetestV3Fields = ['geetest_challenge', 'geetest_validate', 'geetest_seccode'];
  const geetestV4Token = allTokens(geetestV4Fields);
  const geetestV3Token = allTokens(geetestV3Fields);
  const geetestV4Script = Boolean(queryOne('script[src*="gt4.js"], script[src*="geetest.com/v4"]'));
  const geetestV3Script = Boolean(
    queryOne(
      'script[src*="gt.0.4.9.js"], script[src*="/gt.js"], '
      + 'script[src*="geetest.com/get.php"], script[src*="geetest.com/gettype.php"]'
    )
  );
  const geetestWidget = queryOne(
    '.geetest_holder, .geetest_panel, .geetest_radar_btn, iframe[src*="geetest.com"]'
  );
  if (geetestWidget) {
    const sitekeyElement = queryOne('[data-gt], [data-captcha-id]');
    const geetestKind = geetestV4Script
      ? 'v4'
      : geetestV3Script
        ? 'v3'
        : geetestV4Token
          ? 'v4'
          : geetestV3Token
            ? 'v3'
            : 'widget';
    add('geetest', geetestKind, {
      sitekey: sitekeyElement
        ? (sitekeyElement.getAttribute('data-gt') || sitekeyElement.getAttribute('data-captcha-id'))
        : (geetestParams.gt || geetestParams.captcha_id),
      gt: geetestParams.gt,
      challenge: geetestParams.challenge,
      captcha_id: geetestParams.captcha_id,
      geetest_api_server_subdomain: geetestParams.api_server,
      token_present: geetestV3Token || geetestV4Token,
      frame_url: geetestWidget.tagName === 'IFRAME' ? geetestWidget.getAttribute('src') : null,
    });
  } else if (geetestV3Token || geetestV4Token) {
    add('geetest', geetestV4Token ? 'v4' : 'v3', {
      sitekey: geetestParams.gt || geetestParams.captcha_id,
      gt: geetestParams.gt,
      challenge: geetestParams.challenge,
      captcha_id: geetestParams.captcha_id,
      geetest_api_server_subdomain: geetestParams.api_server,
      token_present: geetestV3Token || geetestV4Token,
    });
  }

  const awsWafWidget = queryOne('awswaf-captcha, #aws-waf-captcha, [data-aws-waf]');
  const awsWafScripts = Array.from(document.scripts)
    .map((script) => script.getAttribute('src') || '')
    .filter((src) => /awswaf\\.com|aws-waf/.test(src) || /\\/(?:challenge|captcha)\\.js(?:\\?|$)/.test(src))
    .map((src) => {
      try { return new URL(src, location.href).href; } catch (error) { return src; }
    });
  const awsWafScript = awsWafScripts.length > 0;
  const awsWafChallenge = awsWafScripts.find((src) => /\\/challenge\\.js(?:\\?|$)/.test(src)) || null;
  const awsWafCaptcha = awsWafScripts.find((src) => /\\/captcha\\.js(?:\\?|$)/.test(src)) || null;
  const goku = (typeof window.gokuProps === 'object' && window.gokuProps) ? window.gokuProps : {};
  let awsWafKey = goku.key || null;
  let awsWafIv = goku.iv || null;
  let awsWafContext = goku.context || null;
  if (awsWafChallenge) {
    try {
      const parts = new URL(awsWafChallenge, location.href).pathname.split('/').filter(Boolean);
      const index = parts.indexOf('challenge.js');
      if (index >= 3) {
        awsWafKey = awsWafKey || parts[index - 3];
        awsWafIv = awsWafIv || parts[index - 2];
        awsWafContext = awsWafContext || parts[index - 1];
      }
    } catch (error) {}
  }
  const awsWafToken = tokenFor(['aws-waf-token']);
  if (awsWafWidget || awsWafScript || awsWafToken) {
    add('aws_waf', awsWafWidget ? 'captcha' : 'challenge', {
      sitekey: awsWafWidget ? awsWafWidget.getAttribute('data-api-key') : awsWafKey,
      website_key: awsWafKey,
      iv: awsWafIv,
      context: awsWafContext,
      challenge_script: awsWafChallenge,
      captcha_script: awsWafCaptcha,
      token_present: awsWafToken,
    });
  }

  const arkoseFrame = queryOne(
    'iframe[src*="arkoselabs.com"], iframe[src*="funcaptcha.com"]'
  );
  const arkoseScript = Boolean(queryOne(
    'script[src*="arkoselabs.com"], script[src*="funcaptcha.com"]'
  ));
  const arkoseWidget = realWidget('[data-pkey], #funcaptcha, .funcaptcha');
  const arkoseToken = tokenFor(['fc-token', 'funcaptcha-token', 'arkose-token']);
  let arkoseSitekey = arkoseWidget ? arkoseWidget.getAttribute('data-pkey') : null;
  if (!arkoseSitekey && arkoseFrame) {
    const match = (arkoseFrame.getAttribute('src') || '').match(/([0-9a-fA-F-]{36})/);
    arkoseSitekey = match ? match[1] : null;
  }
  if (arkoseWidget || arkoseFrame || arkoseScript || arkoseToken) {
    add('arkose', 'funcaptcha', {
      sitekey: arkoseSitekey,
      token_present: arkoseToken,
      frame_url: arkoseFrame ? arkoseFrame.getAttribute('src') : null,
    });
  }

  const dataDomeFrame = queryOne(
    'iframe[src*="datadome"], iframe[src*="captcha-delivery.com"]'
  );
  const dataDomeScript = Boolean(queryOne(
    'script[src*="js.datadome.co"], script[src*="datadome"], script[src*="captcha-delivery.com"]'
  ));
  const dataDomeWidget = queryOne(
    '#datadome-captcha, .datadome-captcha, [data-datadome]'
  );
  const dataDomeToken = fieldToken(['datadome', 'dd-captcha', 'datadome-captcha']);
  if (dataDomeWidget || dataDomeFrame) {
    add('datadome', 'captcha', {
      sitekey: dataDomeWidget ? (dataDomeWidget.getAttribute('data-sitekey') || null) : null,
      token_present: dataDomeToken,
      frame_url: dataDomeFrame ? dataDomeFrame.getAttribute('src') : null,
    });
  }

  const perimeterFrame = queryOne(
    'iframe[src*="px-captcha"], iframe[src*="perimeterx"], iframe[src*="humansecurity"]'
  );
  const perimeterScript = Boolean(queryOne(
    'script[src*="px-captcha"], script[src*="perimeterx"], script[src*="humansecurity"]'
  ));
  const perimeterWidget = queryOne(
    '#px-captcha, .px-captcha, [data-px-captcha], #human-captcha'
  );
  const perimeterToken = fieldToken(['_pxCaptcha', 'px-captcha-token', 'human-captcha-token']);
  if (perimeterWidget || perimeterFrame) {
    add('perimeterx', 'captcha', {
      sitekey: perimeterWidget ? (perimeterWidget.getAttribute('data-sitekey') || null) : null,
      token_present: perimeterToken,
      frame_url: perimeterFrame ? perimeterFrame.getAttribute('src') : null,
    });
  }

  const cloudflareWidget = has('#cf-chl-widget') ||
    Boolean(queryOne('[id^="cf-chl-widget"]'));
  const cloudflareInterstitial =
    Boolean(queryOne('script[src*="/cdn-cgi/challenge-platform/"]')) &&
    (/just a moment\\.\\.\\./i.test(document.title) ||
      /performing security verification|verify you are human|checking your browser/i.test(bodyText));
  const cloudflareChallenge = cloudflareWidget || has('#challenge-running') ||
    (has('#challenge-stage') && has('script[src*="challenge-platform"]')) || cloudflareInterstitial;
  if (cloudflareChallenge) {
    add('cloudflare', 'challenge', {
      token_present: tokenFor(['cf-challenge-response']),
    });
  }

  const akamaiFrame = queryOne(
    'iframe[src*="/_sec/cp_challenge/"], iframe[src*="sec-if-cpt"]'
  );
  const akamaiScript = Boolean(queryOne(
    'script[src*="sec-if-cpt"], script[src*="/_sec/"], script[src*="/akam/"]'
  ));
  const akamaiWidget = queryOne(
    '#sec-if-cpt-container, #sec-if-cpt, [data-akamai-challenge]'
  );
  const akamaiToken = fieldToken(['bm-verify', 'akamai-bm-verify', 'sec-if-cpt-response']);
  if (akamaiWidget || akamaiFrame) {
    add('akamai', 'challenge', {
      token_present: akamaiToken,
      frame_url: akamaiFrame ? akamaiFrame.getAttribute('src') : null,
    });
  }

  const kasadaFrame = queryOne(
    'iframe[src*="kasada"], iframe[src*="kpsdk"]'
  );
  const kasadaScript = Boolean(queryOne(
    'script[src*="kpsdk"], script[src*="kasada"]'
  ));
  const kasadaWidget = realWidget('#kasada, [data-kasada]');
  const kasadaToken = fieldToken(['kpsdk-ct', 'kpsdk-cd', 'kpsdk-h', 'kasada-token']);
  if (kasadaWidget || kasadaFrame) {
    add('kasada', 'challenge', {
      token_present: kasadaToken,
      frame_url: kasadaFrame ? kasadaFrame.getAttribute('src') : null,
    });
  }

  const impervaFrame = queryOne(
    'iframe[src*="incapsula"], iframe[src*="imperva"], iframe[src*="/_Incapsula_Resource"]'
  );
  const impervaScript = Boolean(queryOne(
    'script[src*="incapsula"], script[src*="imperva"], script[src*="/_Incapsula_Resource"]'
  ));
  const impervaWidget = queryOne(
    '#incapsula-captcha, .incapsula-captcha, [data-imperva-challenge]'
  );
  const impervaToken = tokenFor(['incap-captcha-response', 'imperva-captcha-token']);
  if (impervaWidget || impervaFrame || impervaScript || impervaToken) {
    add('imperva', impervaWidget ? 'captcha' : 'challenge', {
      token_present: impervaToken,
      frame_url: impervaFrame ? impervaFrame.getAttribute('src') : null,
    });
  }

  const altchaWidget = queryOne('altcha-widget');
  const altchaScript = Boolean(queryOne('script[src*="altcha"]'));
  const altchaName = altchaWidget ? (altchaWidget.getAttribute('name') || 'altcha') : 'altcha';
  const altchaToken = tokenFor([altchaName]);
  if (altchaWidget || altchaScript || altchaToken) {
    add('altcha', altchaWidget ? 'widget' : 'script', {
      sitekey: null,
      solution_field: altchaName,
      token_present: altchaToken,
    });
  }

  const mtcaptchaWidget = queryOne('.mtcaptcha, #mtcaptcha');
  const mtcaptchaScript = Boolean(queryOne('script[src*="mtcaptcha"]'));
  const mtcaptchaToken = tokenFor(['mtcaptcha-verifiedtoken']);
  if (mtcaptchaWidget || mtcaptchaScript || mtcaptchaToken) {
    const mtConfig = typeof mtcaptchaConfig !== 'undefined' ? mtcaptchaConfig : null;
    add('mtcaptcha', 'widget', {
      sitekey: mtConfig && mtConfig.sitekey ? mtConfig.sitekey : null,
      solution_field: 'mtcaptcha-verifiedtoken',
      token_present: mtcaptchaToken,
    });
  }

  const captchaFoxWidget = queryOne('.captchafox, [data-captchafox]');
  const captchaFoxScript = Boolean(queryOne('script[src*="captchafox"]'));
  const captchaFoxToken = tokenFor(['cf-captcha-response']);
  if (captchaFoxWidget || captchaFoxScript || captchaFoxToken) {
    add('captchafox', 'widget', {
      sitekey: captchaFoxWidget ? captchaFoxWidget.getAttribute('data-sitekey') : null,
      solution_field: 'cf-captcha-response',
      callback: callbackName(captchaFoxWidget),
      token_present: captchaFoxToken,
    });
  }

  const prosopoWidget = queryOne('.procaptcha, #procaptcha-container');
  const prosopoScript = Boolean(queryOne('script[src*="prosopo"]'));
  const prosopoToken = tokenFor(['procaptcha-response']);
  if (prosopoWidget || prosopoScript || prosopoToken) {
    add('prosopo', 'widget', {
      sitekey: prosopoWidget ? prosopoWidget.getAttribute('data-sitekey') : null,
      solution_field: 'procaptcha-response',
      token_present: prosopoToken,
    });
  }

  const tencentScript = Boolean(queryOne(
    'script[src*="turing.captcha.qcloud.com"], script[src*="TCaptcha.js"], script[src*="TJNCaptcha"]'
  ));
  const tencentFrame = queryOne(
    'iframe[src*="turing.captcha.qcloud.com"], iframe[src*="captcha.qcloud.com"]'
  );
  const tencentContainer = queryOne('#tcaptcha, #tcaptcha_iframe, [data-tcaptcha]');
  const tencentTicket = tokenFor(['tcaptcha-ticket']);
  const tencentRandstr = tokenFor(['tcaptcha-randstr']);
  const tencentToken = tencentTicket && tencentRandstr;
  if (tencentScript || tencentFrame || tencentContainer) {
    const html = document.documentElement ? document.documentElement.innerHTML : '';
    const match = html.match(/new\\s+TencentCaptcha\\(\\s*['"]([0-9]+)['"]/);
    add('tencent', tencentContainer ? 'widget' : 'script', {
      sitekey: match ? match[1] : null,
      solution_field: null,
      token_present: tencentToken,
    });
  }

  if (!details.length && (has('#challenge-stage') || /verify you are human/i.test(bodyText))) {
    add('challenge', 'interstitial', {});
  }

  const providers = new Set(details.map((detail) => detail.provider));
  if (token(['cf-turnstile-response'])) providers.add('turnstile');
  if (token(['g-recaptcha-response'])) providers.add('recaptcha');
  if (token(['h-captcha-response'])) providers.add('hcaptcha');
  if (friendlyV2Token || friendlyV1Token || friendlyV2Script || friendlyV1Script ||
      friendlyV2Frame || friendlyV1Frame || friendlyElements.length) providers.add('friendlycaptcha');
  if (geetestV3Token || geetestV4Token || geetestWidget) providers.add('geetest');
  if (awsWafWidget || awsWafScript || awsWafToken) providers.add('aws_waf');
  if (arkoseWidget || arkoseFrame || arkoseScript || arkoseToken) providers.add('arkose');
  if (dataDomeWidget || dataDomeFrame || dataDomeScript || dataDomeToken) providers.add('datadome');
  if (perimeterWidget || perimeterFrame || perimeterScript || perimeterToken) providers.add('perimeterx');
  if (cloudflareChallenge) providers.add('cloudflare');
  if (akamaiWidget || akamaiFrame || akamaiScript || akamaiToken) providers.add('akamai');
  if (kasadaWidget || kasadaFrame || kasadaScript || kasadaToken) providers.add('kasada');
  if (impervaWidget || impervaFrame || impervaScript || impervaToken) providers.add('imperva');
  if (altchaWidget || altchaScript || altchaToken) providers.add('altcha');
  if (mtcaptchaWidget || mtcaptchaScript || mtcaptchaToken) providers.add('mtcaptcha');
  if (captchaFoxWidget || captchaFoxScript || captchaFoxToken) providers.add('captchafox');
  if (prosopoWidget || prosopoScript || prosopoToken) providers.add('prosopo');
  if (tencentScript || tencentFrame || tencentContainer || tencentToken) providers.add('tencent');
  const dataDomeSolved = (dataDomeWidget || dataDomeFrame) && dataDomeToken;
  const perimeterSolved = (perimeterWidget || perimeterFrame) && perimeterToken;
  const akamaiSolved = (akamaiWidget || akamaiFrame) && akamaiToken;
  const kasadaSolved = (kasadaWidget || kasadaFrame) && kasadaToken;
  const solved = token(['cf-turnstile-response']) || token(['g-recaptcha-response']) || token(['h-captcha-response']) ||
    friendlySolved || geetestV3Token || geetestV4Token || awsWafToken || arkoseToken ||
    dataDomeSolved || perimeterSolved || token(['cf-challenge-response']) ||
    akamaiSolved || kasadaSolved || impervaToken || altchaToken || mtcaptchaToken ||
    captchaFoxToken || prosopoToken || tencentToken;
  const present = details.length > 0 || solved;
  return {present, providers: [...providers], solved, details};
})()"""


_LOGGER = logging.getLogger(__name__)
_FRAME_PROBE_WORLD = "openbrowser-captcha-detect"
_MAX_FRAME_DEPTH = 16
_DEFAULT_MAX_FRAMES = 64
_MAX_FRAME_LIMIT = 256


def _frame_depth(frames: dict[str, Any], frame_id: str) -> int:
    """Return the parent-chain depth for one frame, bounded against cycles."""
    depth = 0
    seen: set[str] = set()
    current: str | None = frame_id
    while isinstance(current, str) and current and current not in seen:
        seen.add(current)
        frame = frames.get(current)
        if not isinstance(frame, dict):
            break
        parent = frame.get("parentFrameId")
        if not isinstance(parent, str) or not parent:
            break
        depth += 1
        current = parent
        if depth >= _MAX_FRAME_DEPTH:
            break
    return depth


def _sitekey_from_frame_url(url: str) -> str | None:
    """Read a reCAPTCHA-style sitekey from a frame URL query string."""
    try:
        values = parse_qs(urlparse(url).query)
    except Exception:
        return None
    for name in ("k", "sitekey"):
        found = values.get(name)
        if found and found[0]:
            return found[0]
    return None


async def _probe_frame_context(session: Any, frame_id: str) -> int | None:
    """Create an isolated world for a child frame, or None for a root frame."""
    world = await session.cdp_client.send.Page.createIsolatedWorld(
        params={
            "frameId": frame_id,
            "worldName": _FRAME_PROBE_WORLD,
            "grantUniveralAccess": True,
        },
        session_id=session.session_id,
    )
    context_id = world.get("executionContextId") if isinstance(world, dict) else None
    return context_id if isinstance(context_id, int) else None


async def _evaluate_captcha_probe(session: Any, context_id: int | None) -> dict[str, Any] | None:
    """Evaluate the shared probe in one frame context."""
    params: dict[str, Any] = {"expression": CAPTCHA_PROBE_JS, "returnByValue": True}
    if context_id is not None:
        params["contextId"] = context_id
    result = await session.cdp_client.send.Runtime.evaluate(
        params=params,
        session_id=session.session_id,
    )
    value = result.get("result", {}).get("value") if isinstance(result, dict) else None
    return value if isinstance(value, dict) else None


def _detail_score(detail: dict[str, Any]) -> tuple[int, int, int, int, int]:
    """Rank a detail by how much usable widget evidence it carries."""
    return (
        int(bool(detail.get("token_present"))),
        int(bool(detail.get("sitekey"))),
        int(bool(detail.get("callback"))),
        int(bool(detail.get("solution_field"))),
        int(detail.get("frame_depth") or 0),
    )


def _drop_spurious_v3_details(
    details: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    """Drop a bare reCAPTCHA v3 heuristic when another provider has a real widget.

    hCaptcha's reCAPTCHA compatibility shim defines ``grecaptcha``. Without this
    filter, an hCaptcha page reports both hcaptcha and a sitekey-less recaptcha
    v3 detail, and a caller can route to the wrong provider.
    """
    strong_widget = any(
        str(detail.get("provider")) != "recaptcha" or str(detail.get("kind")) != "v3_score" for detail in details
    )
    if not strong_widget:
        return details, False
    kept: list[dict[str, Any]] = []
    dropped = False
    for detail in details:
        spurious = (
            str(detail.get("provider")) == "recaptcha"
            and str(detail.get("kind")) == "v3_score"
            and not detail.get("sitekey")
            and not detail.get("action")
            and not detail.get("token_present")
        )
        if spurious:
            dropped = True
            continue
        kept.append(detail)
    return kept, dropped


def _merge_frame_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge frame probes, prefer richer inner details, and drop outer markers."""
    present = False
    solved = False
    providers: set[str] = set()
    details: list[dict[str, Any]] = []
    for result in results:
        present = present or bool(result.get("present"))
        solved = solved or bool(result.get("solved"))
        for provider in result.get("providers") or []:
            if provider:
                providers.add(str(provider))
        for detail in result.get("details") or []:
            if isinstance(detail, dict):
                details.append(dict(detail))

    deduped: dict[tuple[Any, Any, Any, Any], dict[str, Any]] = {}
    for detail in details:
        key = (
            detail.get("provider"),
            detail.get("kind"),
            detail.get("sitekey"),
            detail.get("solution_field"),
        )
        current = deduped.get(key)
        if current is None:
            deduped[key] = detail
            continue
        if _detail_score(detail) > _detail_score(current):
            merged = dict(current)
            merged.update(detail)
            deduped[key] = merged
        else:
            for field, value in detail.items():
                current.setdefault(field, value)

    merged_details, dropped_bare_v3 = _drop_spurious_v3_details(list(deduped.values()))
    rich_providers = {
        str(detail.get("provider"))
        for detail in merged_details
        if int(detail.get("frame_depth") or 0) > 0
        and (
            detail.get("sitekey")
            or detail.get("token_present")
            or detail.get("callback")
            or detail.get("solution_field")
        )
    }
    filtered = [
        detail
        for detail in merged_details
        if not (
            str(detail.get("provider")) in rich_providers
            and int(detail.get("frame_depth") or 0) == 0
            and detail.get("frame_url")
            and not detail.get("sitekey")
            and not detail.get("token_present")
            and not detail.get("callback")
            and not detail.get("solution_field")
        )
    ]
    if dropped_bare_v3 and not any(str(detail.get("provider")) == "recaptcha" for detail in filtered):
        providers.discard("recaptcha")
    merged_present = present or bool(filtered)
    return {
        "state": captcha_state(merged_present, solved),
        "present": merged_present,
        "solved": solved,
        "providers": sorted(providers),
        "details": filtered,
    }


async def detect_captcha_in_frames(browser_session: Any, *, max_frames: int = _DEFAULT_MAX_FRAMES) -> dict[str, Any]:
    """Probe the focused document and every reachable frame, then merge results.

    The top document remains the first-class result. Child frames are probed in
    isolated worlds so cross-origin CAPTCHA widgets are visible without changing
    focus. Frame metadata is attached to every detail, and generic outer iframe
    markers are dropped when an inner frame reports a richer widget.
    """
    try:
        frame_limit = max(1, min(int(max_frames), _MAX_FRAME_LIMIT))
    except (TypeError, ValueError, OverflowError):
        frame_limit = _DEFAULT_MAX_FRAMES

    try:
        frames, _ = await browser_session.get_all_frames()
    except Exception:
        _LOGGER.debug("captcha frame enumeration failed", exc_info=True)
        frames = {}
    if not isinstance(frames, dict) or not frames:
        try:
            top_session = await browser_session.get_or_create_cdp_session()
            top = await _evaluate_captcha_probe(top_session, None)
        except Exception:
            _LOGGER.debug("captcha top-document probe failed", exc_info=True)
            top = None
        return top or {"present": False, "solved": False, "providers": [], "details": []}

    sessions: dict[str, Any] = {}
    results: list[dict[str, Any]] = []
    processed = 0
    frame_items = list(frames.items())
    frame_items.sort(
        key=lambda item: (
            0 if isinstance(item[1], dict) and not item[1].get("parentFrameId") else 1,
            _frame_depth(frames, item[0]) if isinstance(item[0], str) else 0,
        )
    )
    for frame_id, frame in frame_items:
        if processed >= frame_limit:
            break
        if not isinstance(frame_id, str) or not isinstance(frame, dict):
            continue
        target_id = frame.get("frameTargetId")
        if not isinstance(target_id, str) or not target_id:
            continue
        frame_url = str(frame.get("url") or "")
        if frame_url.startswith(("chrome-error://", "chrome-extension://", "devtools://")):
            continue
        try:
            session = sessions.get(target_id)
            if session is None:
                session = await browser_session.get_or_create_cdp_session(target_id, focus=False)
                sessions[target_id] = session
            context_id = None
            parent_id = frame.get("parentFrameId")
            if isinstance(parent_id, str) and parent_id:
                context_id = await _probe_frame_context(session, frame_id)
                if context_id is None:
                    continue
            probe = await _evaluate_captcha_probe(session, context_id)
        except Exception:
            _LOGGER.debug("captcha frame probe failed frame=%s", frame_id, exc_info=True)
            continue
        if not isinstance(probe, dict):
            continue
        depth = _frame_depth(frames, frame_id)
        frame_sitekey = _sitekey_from_frame_url(frame_url)
        probe_details: list[dict[str, Any]] = []
        for raw_detail in probe.get("details") or []:
            if not isinstance(raw_detail, dict):
                continue
            detail = dict(raw_detail)
            detail.setdefault("frame_id", frame_id)
            detail.setdefault("frame_target_id", target_id)
            detail.setdefault("frame_document_url", frame_url)
            detail["frame_depth"] = depth
            if not detail.get("sitekey") and frame_sitekey:
                detail["sitekey"] = frame_sitekey
                detail["sitekey_source"] = "frame_url"
            elif detail.get("sitekey") and "sitekey_source" not in detail:
                detail["sitekey_source"] = "widget"
            probe_details.append(detail)
        raw_providers = probe.get("providers")
        results.append(
            {
                "present": bool(probe.get("present")),
                "solved": bool(probe.get("solved")),
                "providers": [str(value) for value in raw_providers] if isinstance(raw_providers, list) else [],
                "details": probe_details,
            }
        )
        processed += 1

    if not results:
        try:
            top_session = await browser_session.get_or_create_cdp_session()
            top = await _evaluate_captcha_probe(top_session, None)
        except Exception:
            _LOGGER.debug("captcha top-document fallback probe failed", exc_info=True)
            top = None
        if top:
            results.append(top)
    return _merge_frame_results(results)


def captcha_state(present: bool, solved: bool) -> str:
    """Map widget presence and token state to a typed challenge state."""
    if solved:
        return "solved"
    return "needs_human" if present else "absent"


def normalize_captcha_result(result: Any) -> dict[str, Any]:
    """Normalize a probe result into the public typed shape."""
    if not isinstance(result, dict):
        return {"state": "absent", "present": False, "solved": False, "providers": [], "details": []}
    present = bool(result.get("present"))
    solved = bool(result.get("solved"))
    providers = result.get("providers")
    providers = [str(value) for value in providers] if isinstance(providers, list) else []
    raw_details = result.get("details")
    details = [dict(value) for value in raw_details if isinstance(value, dict)] if isinstance(raw_details, list) else []
    return {
        "state": captcha_state(present, solved),
        "present": present,
        "solved": solved,
        "providers": providers,
        "details": details,
    }


async def wait_for_captcha_state(
    detect: Callable[[], Awaitable[dict[str, Any]]],
    *,
    timeout: float = 30.0,  # noqa: ASYNC109 - the deadline is owned by this polling loop
    poll: float = 0.5,
    wait_for_present: bool = False,
) -> dict[str, Any]:
    """Poll detection until solved, absent, or the bounded deadline expires.

    Returns the last detected state. A timeout returns the last observed state,
    which is ``needs_human`` for a visible challenge and ``absent`` when none was
    found. Set ``wait_for_present=True`` to keep polling through an initially
    absent page and return as soon as a widget appears; this catches a widget
    that loads after the first probe. The deadline is capped at 300 seconds and
    the poll interval is bounded to 0.1 through 2 seconds.
    """
    try:
        timeout_seconds = float(timeout)
    except (TypeError, ValueError, OverflowError):
        timeout_seconds = 30.0
    if timeout_seconds != timeout_seconds or timeout_seconds == float("inf"):
        timeout_seconds = 30.0
    timeout_seconds = min(max(timeout_seconds, 0.0), 300.0)
    try:
        poll_seconds = float(poll)
    except (TypeError, ValueError, OverflowError):
        poll_seconds = 0.5
    if poll_seconds != poll_seconds:
        poll_seconds = 0.5
    poll_seconds = min(max(poll_seconds, 0.1), 2.0)
    deadline = time.monotonic() + timeout_seconds
    result = await detect()
    while True:
        state = result.get("state")
        if state == "solved":
            break
        if state == "absent" and not wait_for_present:
            break
        if state != "absent" and wait_for_present:
            break
        if time.monotonic() >= deadline:
            break
        await asyncio.sleep(min(poll_seconds, max(0.0, deadline - time.monotonic())))
        result = await detect()
    return result
