import { BookIcon, BrainIcon, PulseIcon } from "./icons";
import "./ViewTabs.css";

/** The phone layout's three views: the fly with its controls, the brain with its metrics,
 * and the emotions with the live log. */
export type View = "reader" | "brain" | "feelings";

const TABS: { view: View; label: string; Icon: () => React.ReactNode }[] = [
  { view: "reader", label: "Reader", Icon: BookIcon },
  { view: "brain", label: "Brain", Icon: BrainIcon },
  { view: "feelings", label: "Feelings", Icon: PulseIcon },
];

/** Bottom (or, on a phone held sideways, side) navigation between the views. */
export function ViewTabs({ view, onSelect }: { view: View; onSelect: (view: View) => void }) {
  return (
    <nav className="view-tabs" aria-label="Views">
      {TABS.map(({ view: tabView, label, Icon }) => (
        <button
          key={tabView}
          className="view-tab"
          aria-current={tabView === view ? "page" : undefined}
          onClick={() => onSelect(tabView)}
        >
          <Icon />
          {label}
        </button>
      ))}
    </nav>
  );
}
