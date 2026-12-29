// The server's figures beside the conversation, for Pi started by "hexed here". Alt+S or /stats shows and hides it.
// It only reads: once a second while it is visible, and nothing otherwise.
import { readFileSync } from "node:fs";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { truncateToWidth } from "@earendil-works/pi-tui";

const url = (process.env.HEXED_URL ?? "").replace(/\/v1$/, "");
const key = process.env.HEXED_API_KEY ?? "";
const shortcut = process.env.HEXED_PANEL_KEY ?? "alt+s";
const WIDE = 100;
// Beside the sidebar: the file says 1 while it has room. Then Alt+S is the sidebar's, and this panel stays away.
const side = process.env.HEXED_SIDE;
// Set where a sidebar was wanted and tmux is missing: what to do about it.
const noTmux = process.env.HEXED_NO_TMUX;
const room = (): boolean => {
	try {
		return !!side && readFileSync(side, "utf8").trim() === "1";
	} catch {
		return false;
	}
};

const n = (x: unknown): string => (typeof x === "number" ? Math.round(x).toLocaleString("en-US") : "--");
const speed = (x: unknown): string => (typeof x === "number" && x > 0 ? `${x >= 100 ? n(x) : x.toFixed(1)} tok/s` : "--");
const bar = (part: number, width: number): string => {
	const k = Math.max(0, Math.min(width, Math.round(part * width)));
	return "█".repeat(k) + "░".repeat(width - k);
};

function memory(): string {
	try {
		const t = readFileSync("/proc/meminfo", "utf8");
		const get = (k: string) => Number(new RegExp(`^${k}:\\s+(\\d+)`, "m").exec(t)?.[1]) / 1048576;
		const all = get("MemTotal"), free = get("MemAvailable");
		return Number.isFinite(all - free) ? `${(all - free).toFixed(1)} of ${all.toFixed(1)} GiB used` : "--";
	} catch {
		return "--";
	}
}

// The figures as rows of a name and a value; the first row is the title.
function rows(s: any, problem: string): [string, string][] {
	if (!s) return [["hexed", problem || "asking the server ..."]];
	const live = s.live ?? {}, last = s.last ?? {}, all = s.totals ?? {};
	const reading = live.phase === "reading", used = live.phase === "idle" ? Math.max(0, ...(s.conversations ?? []).filter((c: any, _i: number, a: any[]) => c.idle_seconds === Math.min(...a.map((x) => x.idle_seconds))).map((c: any) => c.tokens)) : (live.prompt_tokens ?? 0) + (live.answer_tokens ?? 0);
	const part = s.context ? used / s.context : 0;
	return [
		["hexed", `${s.model} · ${s.state !== "ready" ? s.state : reading ? `reading ${n(live.read_tokens)} of ${n(live.prompt_tokens)}` : live.phase === "answering" && live.answer_limit ? `answering ${n(live.answer_tokens)} of ${n(live.answer_limit)}` : live.phase}`],
		["writing", speed(live.tokens_per_second ?? last.answer_tokens_per_second)],
		["reading", speed(live.phase === "idle" ? last.prompt_tokens_per_second : live.read_tokens_per_second)],
		["context", `${n(used)} of ${n(s.context)}`],
		["", bar(part, 18)],
		["reused", `${n(live.phase === "idle" ? last.reused_tokens : live.reused_tokens)} tokens`],
		["waiting", n(s.waiting)],
		["NPU", s.power_mode ?? "--"],
		["memory", memory()],
		["total", `${n(all.requests)} requests, ${n(all.answer_tokens)} tokens`],
	];
}

export default function (pi: ExtensionAPI) {
	let shown = false, latest: any, problem = "";
	let timer: ReturnType<typeof setInterval> | undefined;
	let close: (() => void) | undefined, redraw: (() => void) | undefined;

	async function ask(ctx: ExtensionContext) {
		try {
			const r = await fetch(`${url}/v1/status`, { headers: { Authorization: `Bearer ${key}` }, signal: AbortSignal.timeout(3000) });
			if (!r.ok) throw new Error(`the server answers ${r.status}`);
			latest = await r.json(); problem = "";
		} catch (e) {
			latest = undefined; problem = e instanceof Error && e.message.startsWith("the server") ? e.message : "the server does not answer";
		}
		if (!shown) return;
		if (room()) return hide(ctx);
		redraw?.();
		// A narrow terminal has no room beside the conversation: three lines above the input instead.
		const narrow = (process.stdout.columns ?? 80) < WIDE, r = rows(latest, problem), at = (k: string) => r.find((x) => x[0] === k)?.[1] ?? "--";
		ctx.ui.setWidget("hexed", !narrow ? undefined : r.length === 1 ? [`hexed  ${r[0]![1]}`] : [`hexed  ${r[0]![1]}`, `writing ${at("writing")}   reading ${at("reading")}   waiting ${at("waiting")}`, `context ${at("context")}   reused ${at("reused")}`]);
	}

	function hide(ctx?: ExtensionContext) {
		shown = false; clearInterval(timer); timer = undefined;
		close?.(); close = redraw = undefined;
		ctx?.ui.setWidget("hexed", undefined);
	}

	function toggle(ctx: ExtensionContext) {
		if (!ctx.hasUI) return;
		if (shown) return hide(ctx);
		if (room()) return ctx.ui.notify("Alt+S shows and hides the figures", "info");
		shown = true;
		void ctx.ui.custom<void>(
			(tui, theme, _keys, done) => {
				close = () => done(); redraw = () => tui.requestRender();
				return {
					invalidate() {},
					render(width: number): string[] {
						const inner = Math.max(1, width - 2), edge = (s: string) => theme.fg("border", s);
						const line = (s: string) => edge("│") + truncateToWidth(` ${s}`, inner, "…", true) + edge("│");
						const [title, ...rest] = rows(latest, problem);
						return [
							edge(`╭${"─".repeat(inner)}╮`),
							line(`${theme.fg("accent", title![0])}  ${title![1]}`),
							...rest.map(([k, v]) => line(`${theme.fg("dim", k.padEnd(8))} ${v}`)),
							...(noTmux ? [line(theme.fg("dim", "tmux is missing: no full sidebar"))] : []),
							line(theme.fg("dim", `${shortcut} hides this`)),
							edge(`╰${"─".repeat(inner)}╯`),
						];
					},
				};
			},
			{ overlay: true, overlayOptions: { anchor: "top-right", width: "35%", minWidth: 40, margin: { top: 1, right: 1 }, nonCapturing: true, visible: (columns: number) => columns >= WIDE } },
		);
		void ask(ctx);
		timer = setInterval(() => void ask(ctx), 1000);
	}

	pi.registerShortcut(shortcut as any, { description: "Show or hide the figures of the hexed server", handler: async (ctx) => toggle(ctx) });
	pi.registerCommand("stats", { description: "Show or hide the figures of the hexed server", handler: async (_args, ctx) => toggle(ctx) });
	let told = !noTmux;
	pi.on("session_start", async (_event, ctx) => {
		if (told || !ctx.hasUI) return;
		told = true;
		ctx.ui.notify(`hexed has no full sidebar here, because tmux was not found. ${noTmux}`, "warning");
	});
	pi.on("session_shutdown", async () => hide());
}
