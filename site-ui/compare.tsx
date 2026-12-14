"use client";
import { useRef, useState, type PointerEvent } from "react";
// Adapted from Aceternity UI Compare (Manu Arora). See SOURCES.md.
import { AnimatePresence, motion } from "motion/react";
const cn = (...classes: (string | undefined)[]) => classes.filter(Boolean).join(" ");


interface CompareProps {
  label: string;
  firstAlt: string;
  secondAlt: string;
  firstImage?: string;
  secondImage?: string;
  className?: string;
  firstImageClassName?: string;
  secondImageClassname?: string;
  initialSliderPercentage?: number;
  onPositionChange: (value: number) => void;
  showHandlebar?: boolean;
}
export const Compare = ({
  label, firstAlt, secondAlt,
  firstImage = "",
  secondImage = "",
  className,
  firstImageClassName,
  secondImageClassname,
  initialSliderPercentage = 50,
  onPositionChange,
  showHandlebar = true,
}: CompareProps) => {
  const [sliderXPercent, setSliderXPercent] = useState(initialSliderPercentage);
  const activePointer = useRef<number | null>(null);

  function setPosition(value: number) {
    const clamped = Math.max(0, Math.min(100, value));
    setSliderXPercent(clamped);
    onPositionChange(clamped);
  }

  function moveToPointer(event: PointerEvent<HTMLDivElement>) {
    const box = event.currentTarget.getBoundingClientRect();
    if (box.width) setPosition(100 * (event.clientX - box.left) / box.width);
  }

  return (
    <div
      role="slider" tabIndex={0} aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(sliderXPercent)}
      onKeyDown={event => {
        const step = event.shiftKey ? 10 : 1;
        const next = {ArrowLeft: sliderXPercent-step, ArrowRight: sliderXPercent+step, Home: 0, End: 100}[event.key];
        if (next === undefined) return;
        event.preventDefault(); setPosition(next);
      }}
      className={cn("aceternity-compare", className)}
      style={{position: "relative", cursor: "ew-resize"}}
      onPointerDown={event => {
        if (!event.isPrimary || event.button !== 0 || activePointer.current !== null) return;
        activePointer.current = event.pointerId;
        event.currentTarget.setPointerCapture(event.pointerId);
        moveToPointer(event);
      }}
      onPointerMove={event => {
        if (activePointer.current === event.pointerId) moveToPointer(event);
      }}
      onPointerUp={event => {
        if (activePointer.current !== event.pointerId) return;
        moveToPointer(event);
        activePointer.current = null;
      }}
      onLostPointerCapture={event => {
        if (activePointer.current === event.pointerId) activePointer.current = null;
      }}
    >
      <AnimatePresence initial={false}>
        <motion.div
          className="ac-beam"
          style={{
            left: `${sliderXPercent}%`,
            top: "0",
            zIndex: 40,
          }}
          transition={{ duration: 0 }}
        >
          <div className="ac-glow" />
          {showHandlebar && (
            <div className="ac-handle">
              <span aria-hidden="true">↔</span>
            </div>
          )}
        </motion.div>
      </AnimatePresence>
      <div className="ac-layer">
        <AnimatePresence initial={false}>
          {firstImage ? (
            <motion.div
              className={cn(
                "ac-first",
                firstImageClassName
              )}
              style={{
                clipPath: `inset(0 ${100 - sliderXPercent}% 0 0)`,
              }}
              transition={{ duration: 0 }}
            >
              <img
                alt={firstAlt}
                src={firstImage}
                className={cn(
                  "ac-image",
                  firstImageClassName
                )}
                draggable={false}
              />
            </motion.div>
          ) : null}
        </AnimatePresence>
      </div>

      <AnimatePresence initial={false}>
        {secondImage ? (
          <motion.img
            className={cn(
              "ac-image",
              secondImageClassname
            )}
            alt={secondAlt}
            src={secondImage}
            draggable={false}
          />
        ) : null}
      </AnimatePresence>
    </div>
  );
};
