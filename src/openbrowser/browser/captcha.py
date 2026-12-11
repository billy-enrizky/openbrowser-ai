"""Detect common CAPTCHA widgets and report a typed challenge state.

Detection only. Solving stays with a human or a provider the user chooses.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any

CAPTCHA_STATES = frozenset({"absent", "needs_human", "solved"})

CAPTCHA_PROBE_JS = """(() => {
  const bodyText = (document.body && document.body.innerText ? document.body.innerText : '').slice(0, 20000);
  const has = (selector) => Boolean(document.querySelector(selector));
  const fieldsByName = (name) => Array.from(
    document.querySelectorAll('textarea[name], input[name]')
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
    const frame = document.querySelector(selector);
    if (!frame) return null;
    try { return new URL(frame.src).searchParams.get('sitekey'); } catch (error) { return null; }
  };
  const details = [];
  const add = (provider, kind, extra = {}) => details.push({provider, kind, ...extra});
  const tokenFor = (names) => token(names);
  const realWidget = (selector) => Array.from(document.querySelectorAll(selector)).find(
    (element) => !['SVG', 'IMG', 'PATH', 'USE'].includes(element.tagName)
      && !element.closest('.captcha_icon_src, .captcha_icon, #template, .hidden')
  ) || null;

  const turnstileElements = Array.from(document.querySelectorAll('.cf-turnstile'));
  if (turnstileElements.length) {
    for (const element of turnstileElements) {
      add('turnstile', element.getAttribute('data-size') === 'invisible' ? 'invisible' : 'managed', {
        sitekey: sitekey(element),
        callback: callbackName(element),
        token_present: tokenFor(['cf-turnstile-response']),
      });
    }
  } else if (has('iframe[src*="challenges.cloudflare.com"]') || has('#cf-challenge-running')) {
    const frame = document.querySelector('iframe[src*="challenges.cloudflare.com"]');
    add('turnstile', has('#cf-challenge-running') ? 'interstitial' : 'managed', {
      frame_url: frame ? frame.getAttribute('src') : null,
    });
  }

  const recaptchaV2 = Array.from(document.querySelectorAll('.g-recaptcha'));
  const recaptchaV2Frame = document.querySelector(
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
    const v3Script = document.querySelector('script[src*="recaptcha"][src*="render="]');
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
      const actionElement = document.querySelector('[data-action]');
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

  const hcaptchaElements = Array.from(document.querySelectorAll('.h-captcha'));
  if (hcaptchaElements.length) {
    for (const element of hcaptchaElements) {
      add('hcaptcha', element.getAttribute('data-size') === 'invisible' ? 'invisible' : 'checkbox', {
        sitekey: sitekey(element),
        callback: callbackName(element),
        token_present: tokenFor(['h-captcha-response']),
      });
    }
  } else if (has('iframe[src*="hcaptcha.com"]')) {
    const frame = document.querySelector('iframe[src*="hcaptcha.com"]');
    add('hcaptcha', 'checkbox', {frame_url: frame ? frame.getAttribute('src') : null});
  }

  const friendlyV2Script = Boolean(document.querySelector(
    'script[src*="@friendlycaptcha/sdk"], script[src*="frcapi.com/api/v2"], script[src*="friendlycaptcha.com/api/v2"]'
  ));
  const friendlyV1Script = Boolean(document.querySelector(
    'script[src*="friendly-challenge"], script[src*="api/v1/puzzle"], script[src*="friendlycaptcha.com/api/v1"]'
  ));
  const friendlyV2Frame = document.querySelector(
    'iframe[src*="frcapi.com/api/v2"], iframe[src*="friendlycaptcha.com/api/v2"]'
  );
  const friendlyV1Frame = document.querySelector(
    'iframe[src*="api.friendlycaptcha.com/api/v1"], iframe[src*="eu-api.friendlycaptcha.eu/api/v1"]'
  );
  const friendlyV2Token = tokenFor(['frc-captcha-response']);
  const friendlyV1Token = tokenFor(['frc-captcha-solution']);
  const friendlyElements = Array.from(document.querySelectorAll('.frc-captcha'));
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
  const geetestV4Script = Boolean(document.querySelector('script[src*="gt4.js"], script[src*="geetest.com/v4"]'));
  const geetestV3Script = Boolean(document.querySelector('script[src*="gt.0.4.9.js"], script[src*="geetest.com"]'));
  const geetestWidget = document.querySelector(
    '.geetest_holder, .geetest_panel, .geetest_radar_btn, iframe[src*="geetest.com"]'
  );
  if (geetestWidget) {
    const sitekeyElement = document.querySelector('[data-gt], [data-captcha-id]');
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
  } else if (geetestV3Token || geetestV4Token || geetestV3Script || geetestV4Script) {
    add('geetest', geetestV4Token || geetestV4Script ? 'v4' : 'v3', {
      sitekey: geetestParams.gt || geetestParams.captcha_id,
      gt: geetestParams.gt,
      challenge: geetestParams.challenge,
      captcha_id: geetestParams.captcha_id,
      geetest_api_server_subdomain: geetestParams.api_server,
      token_present: geetestV3Token || geetestV4Token,
    });
  }

  const awsWafWidget = document.querySelector('awswaf-captcha, #aws-waf-captcha, [data-aws-waf]');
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

  const arkoseFrame = document.querySelector(
    'iframe[src*="arkoselabs.com"], iframe[src*="funcaptcha.com"]'
  );
  const arkoseScript = Boolean(document.querySelector(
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

  const dataDomeFrame = document.querySelector(
    'iframe[src*="datadome"], iframe[src*="captcha-delivery.com"]'
  );
  const dataDomeScript = Boolean(document.querySelector(
    'script[src*="js.datadome.co"], script[src*="datadome"], script[src*="captcha-delivery.com"]'
  ));
  const dataDomeWidget = document.querySelector(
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

  const perimeterFrame = document.querySelector(
    'iframe[src*="px-captcha"], iframe[src*="perimeterx"], iframe[src*="humansecurity"]'
  );
  const perimeterScript = Boolean(document.querySelector(
    'script[src*="px-captcha"], script[src*="perimeterx"], script[src*="humansecurity"]'
  ));
  const perimeterWidget = document.querySelector(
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
    Boolean(document.querySelector('[id^="cf-chl-widget"]'));
  const cloudflareInterstitial =
    Boolean(document.querySelector('script[src*="/cdn-cgi/challenge-platform/"]')) &&
    (/just a moment\\.\\.\\./i.test(document.title) ||
      /performing security verification|verify you are human|checking your browser/i.test(bodyText));
  const cloudflareChallenge = cloudflareWidget || has('#challenge-running') ||
    (has('#challenge-stage') && has('script[src*="challenge-platform"]')) || cloudflareInterstitial;
  if (cloudflareChallenge) {
    add('cloudflare', 'challenge', {
      token_present: tokenFor(['cf-challenge-response']),
    });
  }

  const akamaiFrame = document.querySelector(
    'iframe[src*="/_sec/cp_challenge/"], iframe[src*="sec-if-cpt"]'
  );
  const akamaiScript = Boolean(document.querySelector(
    'script[src*="sec-if-cpt"], script[src*="/_sec/"], script[src*="/akam/"]'
  ));
  const akamaiWidget = document.querySelector(
    '#sec-if-cpt-container, #sec-if-cpt, [data-akamai-challenge]'
  );
  const akamaiToken = fieldToken(['bm-verify', 'akamai-bm-verify', 'sec-if-cpt-response']);
  if (akamaiWidget || akamaiFrame) {
    add('akamai', 'challenge', {
      token_present: akamaiToken,
      frame_url: akamaiFrame ? akamaiFrame.getAttribute('src') : null,
    });
  }

  const kasadaFrame = document.querySelector(
    'iframe[src*="kasada"], iframe[src*="kpsdk"]'
  );
  const kasadaScript = Boolean(document.querySelector(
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

  const impervaFrame = document.querySelector(
    'iframe[src*="incapsula"], iframe[src*="imperva"], iframe[src*="/_Incapsula_Resource"]'
  );
  const impervaScript = Boolean(document.querySelector(
    'script[src*="incapsula"], script[src*="imperva"], script[src*="/_Incapsula_Resource"]'
  ));
  const impervaWidget = document.querySelector(
    '#incapsula-captcha, .incapsula-captcha, [data-imperva-challenge]'
  );
  const impervaToken = tokenFor(['incap-captcha-response', 'imperva-captcha-token']);
  if (impervaWidget || impervaFrame || impervaScript || impervaToken) {
    add('imperva', impervaWidget ? 'captcha' : 'challenge', {
      token_present: impervaToken,
      frame_url: impervaFrame ? impervaFrame.getAttribute('src') : null,
    });
  }

  const altchaWidget = document.querySelector('altcha-widget');
  const altchaScript = Boolean(document.querySelector('script[src*="altcha"]'));
  const altchaName = altchaWidget ? (altchaWidget.getAttribute('name') || 'altcha') : 'altcha';
  const altchaToken = tokenFor([altchaName]);
  if (altchaWidget || altchaScript || altchaToken) {
    add('altcha', altchaWidget ? 'widget' : 'script', {
      sitekey: null,
      solution_field: altchaName,
      token_present: altchaToken,
    });
  }

  const mtcaptchaWidget = document.querySelector('.mtcaptcha, #mtcaptcha');
  const mtcaptchaScript = Boolean(document.querySelector('script[src*="mtcaptcha"]'));
  const mtcaptchaToken = tokenFor(['mtcaptcha-verifiedtoken']);
  if (mtcaptchaWidget || mtcaptchaScript || mtcaptchaToken) {
    const mtConfig = typeof mtcaptchaConfig !== 'undefined' ? mtcaptchaConfig : null;
    add('mtcaptcha', 'widget', {
      sitekey: mtConfig && mtConfig.sitekey ? mtConfig.sitekey : null,
      solution_field: 'mtcaptcha-verifiedtoken',
      token_present: mtcaptchaToken,
    });
  }

  const captchaFoxWidget = document.querySelector('.captchafox, [data-captchafox]');
  const captchaFoxScript = Boolean(document.querySelector('script[src*="captchafox"]'));
  const captchaFoxToken = tokenFor(['cf-captcha-response']);
  if (captchaFoxWidget || captchaFoxScript || captchaFoxToken) {
    add('captchafox', 'widget', {
      sitekey: captchaFoxWidget ? captchaFoxWidget.getAttribute('data-sitekey') : null,
      solution_field: 'cf-captcha-response',
      callback: callbackName(captchaFoxWidget),
      token_present: captchaFoxToken,
    });
  }

  const prosopoWidget = document.querySelector('.procaptcha, #procaptcha-container');
  const prosopoScript = Boolean(document.querySelector('script[src*="prosopo"]'));
  const prosopoToken = tokenFor(['procaptcha-response']);
  if (prosopoWidget || prosopoScript || prosopoToken) {
    add('prosopo', 'widget', {
      sitekey: prosopoWidget ? prosopoWidget.getAttribute('data-sitekey') : null,
      solution_field: 'procaptcha-response',
      token_present: prosopoToken,
    });
  }

  const tencentScript = Boolean(document.querySelector(
    'script[src*="turing.captcha.qcloud.com"], script[src*="TCaptcha.js"], script[src*="TJNCaptcha"]'
  ));
  const tencentFrame = document.querySelector(
    'iframe[src*="turing.captcha.qcloud.com"], iframe[src*="captcha.qcloud.com"]'
  );
  const tencentContainer = document.querySelector('#tcaptcha, #tcaptcha_iframe, [data-tcaptcha]');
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
  if (geetestV3Token || geetestV4Token || geetestV3Script || geetestV4Script || geetestWidget) providers.add('geetest');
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
