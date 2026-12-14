import { PerformanceCard } from './performance-card';
import { SegmentedControl } from './segmented-tabs';
import { AnimatedBeam } from './animated-beam';
import { GlowingEffect } from './glowing-effect';
import { createRoot, type Root } from 'react-dom/client';
import { Compare } from './compare';
import { NumberTicker } from './number-ticker';

const roots = new WeakMap<Element, Root>();
function rootFor(node: Element) {
  let root = roots.get(node);
  if (!root) { root = createRoot(node); roots.set(node, root); }
  return root;
}
export function unmount(node: Element) {
  roots.get(node)?.unmount();
  roots.delete(node);
}
const positions = new WeakMap<Element, Map<string, number>>();
export function compare(node: Element, images: string[], label: string, scene: string) {
  const imageKey = images.join('|');
  const saved = positions.get(node) ?? new Map<string, number>();
  positions.set(node, saved);
  rootFor(node).render(<><Compare key={imageKey} label={label}
    initialSliderPercentage={saved.get(imageKey) ?? 50} onPositionChange={value => saved.set(imageKey, value)}
    firstImage={images[0]} secondImage={images[1]} firstAlt={`${scene} T₁`} secondAlt={`${scene} T₂`}
    /><span className="ac-epoch ac-t1">T₁</span><span className="ac-epoch ac-t2">T₂</span></>);
}
export function ticker(node: Element, value: number, suffix: string) {
  rootFor(node).render(<><NumberTicker value={value} decimalPlaces={2} />{suffix}</>);
}

export function glow(node: Element) {
  rootFor(node).render(<GlowingEffect disabled={false} spread={38} proximity={36} borderWidth={2} movementDuration={0.5} />);
}

export function flowBeams(host: Element, chart: HTMLElement) {
  const container = { current: chart };
  const links = Array.from(chart.querySelectorAll<HTMLElement>('.flow-out'));
  const ends = chart.querySelectorAll<HTMLElement>('.flow-in');
  rootFor(host).render(<>{links.map((from, i) => <AnimatedBeam key={i}
    className="flow-beam" containerRef={container} fromRef={{current:from}} toRef={{current:ends[i]}}
    duration={2} delay={i * 0.5} repeat={2} pathColor="var(--line)" pathOpacity={1}
    gradientStartColor="var(--blue)" gradientStopColor="var(--gold)" />)}</>);
}

export function tabs(host: HTMLElement, labels:string[], selected:number, ariaLabel:string, change:(i:number)=>void) {
  rootFor(host).render(<SegmentedControl options={labels.map((label,i)=>({label,value:String(i)}))}
    value={String(selected)} idPrefix={host.id} ariaLabel={ariaLabel} onChange={v=>change(Number(v))}/>);
}
export function performanceCard(host:Element,title:string,mainValue:number,baseline:number,competitors:{name:string,value:number}[],comparisonLabel:string) {
  rootFor(host).render(<PerformanceCard {...{title,mainValue,baseline,competitors,comparisonLabel}}/>);
}
