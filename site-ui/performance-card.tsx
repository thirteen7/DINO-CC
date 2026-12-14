// Adapted from Kavi Katiyar's Performance Benchmark Card, registry item 8570.
import * as React from "react";
import { motion, useSpring, useTransform, useInView, useReducedMotion } from "motion/react";
interface Competitor {name:string; value:number}
interface PerformanceCardProps {title:string; mainValue:number; baseline:number; competitors:Competitor[]; comparisonLabel:string}
// Animated number component
const AnimatedNumber = ({ value }: { value: number }) => {
  const ref = React.useRef(null);
  const isInView = useInView(ref, { once: true });
  const spring = useSpring(0, {
    mass: 0.8,
    stiffness: 75,
    damping: 15,
  });
  const display = useTransform(spring, (current) =>
    current.toFixed(2)
  );

  React.useEffect(() => {
    if (isInView) {
      spring.set(value);
    }
  }, [spring, value, isInView]);

  return <motion.span ref={ref}>{display}</motion.span>;
};


export function PerformanceCard({title, mainValue, baseline, competitors, comparisonLabel}:PerformanceCardProps) {
  const cardRef = React.useRef<HTMLDivElement>(null);
  const isInView = useInView(cardRef, {once:true});
  const reduced = useReducedMotion();
  const maxValue = Math.max(mainValue, baseline, ...competitors.map(c=>c.value));
  return <div className="performance-card" ref={cardRef}>
    <div className="bench-lead"><div className="micro">{title} · CIDEr-D</div><h3>DINO-CC</h3>
      <strong aria-label={mainValue.toFixed(2)}>{reduced ? mainValue.toFixed(2) : <AnimatedNumber value={mainValue}/>}</strong>
      <span className="badge">+{(mainValue-baseline).toFixed(2)} {comparisonLabel}</span>
      <div className="perf-gauge" aria-hidden="true"><motion.i initial={false} animate={{width:(isInView || reduced) ? `${mainValue/maxValue*100}%` : '0%'}} transition={{duration:reduced?0:0.6}}/><span style={{left:`${baseline/maxValue*100}%`}}/></div>
      <small>RSCaMa (CE) · {baseline.toFixed(2)}</small></div>
    <div className="bench-bars">{[{name:'DINO-CC',value:mainValue},...competitors].map((competitor,i)=><div key={competitor.name} className="barrow"><span>{competitor.name}</span><div className="track"><motion.i className={i?'slate':''} initial={false} animate={{width:`${competitor.value/maxValue*100}%`}} transition={{duration:reduced?0:0.3}}/></div><strong>{competitor.value.toFixed(2)}</strong></div>)}</div>
  </div>;
}
