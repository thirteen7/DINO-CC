"use client";

import { useId, useRef, type KeyboardEvent, type ReactNode } from "react";
import { motion, useReducedMotion } from "motion/react";
// SegmentedControl from Emirhan Albayrak’s Segmented Tabs, registry item 47859.

export interface SegmentedOption<T extends string = string> {
  value: T;
  label: string;
  icon?: ReactNode;
}

/* ------------------------------------------------------------------ */
/* Reusable segmented control                                          */
/* ------------------------------------------------------------------ */

export interface SegmentedControlProps<T extends string> {
  options: SegmentedOption<T>[];
  value: T;
  onChange: (value: T) => void;
  size?: "md" | "sm";
  iconOnly?: boolean;
  ariaLabel: string;
  idPrefix?: string;
  className?: string;
}

export function SegmentedControl<T extends string>({
  options,
  value,
  onChange,
  size = "md",
  iconOnly = false,
  ariaLabel,
  idPrefix,
  className,
}: SegmentedControlProps<T>) {
  const layout = useId();
  const reduced = useReducedMotion();
  const refs = useRef<(HTMLButtonElement | null)[]>([]);

  const onKey = (e: KeyboardEvent<HTMLDivElement>) => {
    const i = options.findIndex((o) => o.value === value);
    let n = -1;
    if (e.key === "ArrowRight") n = (i + 1) % options.length;
    else if (e.key === "ArrowLeft") n = (i - 1 + options.length) % options.length;
    else if (e.key === "Home") n = 0;
    else if (e.key === "End") n = options.length - 1;
    if (n < 0) return;
    e.preventDefault();
    onChange(options[n].value);
    refs.current[n]?.focus();
  };

  return (
    <div
      role="tablist"
      aria-label={ariaLabel}
      onKeyDown={onKey}
      className="sc-list"
    >
      {options.map((o, i) => {
        const selected = o.value === value;
        return (
          <button
            key={o.value}
            ref={(el) => {
              refs.current[i] = el;
            }}
            id={idPrefix ? `${idPrefix}-tab-${o.value}` : undefined}
            type="button"
            role="tab"
            aria-selected={selected}
            aria-controls={idPrefix ? `${idPrefix}-panel-${o.value}` : undefined}
            aria-label={iconOnly ? o.label : undefined}
            title={iconOnly ? o.label : undefined}
            tabIndex={selected ? 0 : -1}
            onClick={() => onChange(o.value)}
            className="sc-tab"
          >
            {selected && (
              <motion.span
                layoutId={`${layout}-thumb`}
                transition={reduced ? {duration: 0} : {type: "spring", stiffness: 500, damping: 38}}
                className="sc-thumb"
              />
            )}
            {o.icon && <span className="relative [&>svg]:h-3.5 [&>svg]:w-3.5">{o.icon}</span>}
            {!iconOnly && <span className="sc-label">{o.label}</span>}
          </button>
        );
      })}
    </div>
  );
}
