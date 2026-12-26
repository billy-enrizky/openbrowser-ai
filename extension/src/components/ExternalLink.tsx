import { toast } from "sonner";
import type { AnchorHTMLAttributes, MouseEvent } from "react";
import { userErrorMessage, type BrokerClient } from "../lib/protocol";
import { openExternalLink, openLinksBehaviorFromPreferences } from "../lib/external-link";
import { useWorkspaceStore } from "../state/store";

interface ExternalLinkProps extends Omit<AnchorHTMLAttributes<HTMLAnchorElement>, "href"> {
  broker?: BrokerClient;
  href: string;
}

export function ExternalLink({
  broker,
  href,
  children,
  onClick,
  onAuxClick,
  target,
  rel,
  ...rest
}: ExternalLinkProps) {
  const behavior = useWorkspaceStore((state) => openLinksBehaviorFromPreferences(state.preferences));

  if (!broker) {
    return (
      <a href={href} target={target ?? "_blank"} rel={rel ?? "noreferrer"} {...rest}>
        {children}
      </a>
    );
  }

  const open = async (forceNewTab: boolean) => {
    try {
      const result = await openExternalLink(broker, href, behavior, { forceNewTab });
      if (result === "declined") toast("Link not opened");
    } catch (error) {
      toast.error(userErrorMessage(error, "Could not open link"));
    }
  };

  const handleClick = (event: MouseEvent<HTMLAnchorElement>) => {
    onClick?.(event);
    if (event.defaultPrevented || event.button !== 0) return;
    event.preventDefault();
    event.stopPropagation();
    const forceNewTab = event.metaKey || event.ctrlKey || event.shiftKey || event.altKey;
    void open(forceNewTab);
  };

  const handleAuxClick = (event: MouseEvent<HTMLAnchorElement>) => {
    onAuxClick?.(event);
    if (event.defaultPrevented || event.button !== 1) return;
    event.preventDefault();
    event.stopPropagation();
    void open(true);
  };

  return (
    <a
      data-external-link="true"
      href={href}
      target={target ?? "_blank"}
      rel={rel ?? "noreferrer"}
      {...rest}
      onClick={handleClick}
      onAuxClick={handleAuxClick}
    >
      {children}
    </a>
  );
}
