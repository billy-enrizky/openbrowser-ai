import { cva, type VariantProps } from "class-variance-authority";
import { clsx } from "clsx";
import { forwardRef, type ButtonHTMLAttributes, type InputHTMLAttributes, type SelectHTMLAttributes, type ReactNode } from "react";

const button = cva("button", {
  variants: {
    variant: {
      primary: "button-primary",
      secondary: "button-secondary",
      ghost: "button-ghost",
      danger: "button-danger",
    },
    size: {
      sm: "button-sm",
      md: "button-md",
      icon: "button-icon",
    },
  },
  defaultVariants: { variant: "secondary", size: "md" },
});

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement>, VariantProps<typeof button> {
  loading?: boolean;
}

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(function Button(
  { className, variant, size, loading, disabled, children, "aria-busy": ariaBusy, ...props },
  ref,
) {
  return (
    <button
      ref={ref}
      className={clsx(button({ variant, size }), className)}
      disabled={disabled || loading}
      aria-busy={loading ? true : ariaBusy}
      {...props}
    >
      {loading ? <span className="spinner" aria-hidden="true" /> : null}
      {children}
    </button>
  );
});

export function Card({ className, children, ...props }: { className?: string; children: ReactNode } & React.HTMLAttributes<HTMLElement>) {
  return (
    <section className={clsx("card", className)} {...props}>
      {children}
    </section>
  );
}

export function CardHeader({ title, action }: { title: ReactNode; action?: ReactNode }) {
  return (
    <header className="card-header">
      <div className="card-heading">
        <h2>{title}</h2>
      </div>
      {action ? <div className="card-action">{action}</div> : null}
    </header>
  );
}

export function Badge({ children, tone = "warning" }: { children: ReactNode; tone?: "success" | "warning" | "danger" }) {
  return <span className={`badge badge-${tone}`}>{children}</span>;
}

export function Field({ label, htmlFor, help, children }: { label: string; htmlFor: string; help?: string; children: ReactNode }) {
  return (
    <div className="field" title={help || undefined}>
      <label htmlFor={htmlFor}>{label}</label>
      {children}
    </div>
  );
}

export const Input = forwardRef<HTMLInputElement, InputHTMLAttributes<HTMLInputElement>>(function Input({ className, ...props }, ref) {
  return <input ref={ref} className={clsx("input", className)} {...props} />;
});

export const Select = forwardRef<HTMLSelectElement, SelectHTMLAttributes<HTMLSelectElement>>(function Select({ className, children, ...props }, ref) {
  return (
    <select ref={ref} className={clsx("input", "select", className)} {...props}>
      {children}
    </select>
  );
});

export function StatusPill({ status }: { status: string }) {
  const tone = status === "connected" ? "success" : status === "error" ? "danger" : status === "reconnecting" || status === "connecting" ? "warning" : "neutral";
  return <span className={`status-text status-${tone}`}>{status}</span>;
}

export function EmptyState({ title, detail }: { title: string; detail?: string }) {
  return (
    <div className="empty-state">
      <p className="empty-title">{title}</p>
      {detail ? <p className="empty-detail">{detail}</p> : null}
    </div>
  );
}

export function LoadingState({
  className,
  children,
  ...props
}: React.HTMLAttributes<HTMLDivElement>) {
  return (
    <div className={clsx("loading-state", className)} role="status" aria-live="polite" {...props}>
      <span className="spinner" aria-hidden="true" />
      <span>{children}</span>
    </div>
  );
}

export function Skeleton({ rows = 3, label = "Loading" }: { rows?: number; label?: string }) {
  return (
    <div className="skeleton" role="status" aria-live="polite" aria-label={label}>
      <div className="skeleton-head" aria-hidden="true">
        <span className="spinner" />
      </div>
      {Array.from({ length: rows }, (_, index) => <span key={index} className="skeleton-line" aria-hidden="true" />)}
    </div>
  );
}

export function ShowMore({ onClick, label = "Show more", loading = false }: { onClick: () => void; label?: string; loading?: boolean }) {
  return (
    <div className="show-more">
      <Button variant="ghost" size="sm" onClick={onClick} loading={loading}>{label}</Button>
    </div>
  );
}

export function InlineMeta({ children, className }: { children: ReactNode; className?: string }) {
  return <div className={clsx("inline-meta", className)}>{children}</div>;
}
