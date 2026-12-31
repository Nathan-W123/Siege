"""Run the calibrated live-play bridge."""
from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

from src.live.config import LiveConfig, Rect, load_live_config
from src.live.device import ADBDevice, LiveDevice, WindowsDesktopDevice
from src.live.runner import (LiveMatchRunner, match_on_screen, own_elixir, scaled_point,
                             scaled_rect)
from src.live.vision import mean_luma, mean_saturation
from src.viz import attach as viz
from src.viz import telemetry


def diagnose(config: LiveConfig, device: LiveDevice, out_path: Path) -> None:
    """Capture one screenshot and print everything that is read from it.

    Point this at whatever screen is giving false positives (e.g. the home
    screen) and compare its numbers against a capture taken mid-match to pick
    a `match_indicator` rect and thresholds that actually separate the two.
    """
    image = device.screenshot()
    image.save(out_path)
    print(f"Captured {image.size[0]}x{image.size[1]} screenshot -> {out_path}")

    indicator_rect = scaled_rect(config, config.match_indicator, image.size)
    saturation = mean_saturation(image, indicator_rect)
    verdict = "IN MATCH" if saturation >= config.match_min_saturation else "not in match"
    print(
        f"match_indicator {indicator_rect}: saturation={saturation:.3f} "
        f"(threshold={config.match_min_saturation:.3f}) -> {verdict}"
    )

    for slot, region in enumerate(config.card_ready_regions):
        rect = scaled_rect(config, region, image.size)
        luma = mean_luma(image, rect)
        ready = "ready" if luma >= config.card_ready_min_luma else "not ready"
        print(f"card_ready_regions[{slot}] {rect}: luma={luma:.1f} (threshold={config.card_ready_min_luma:.1f}) -> {ready}")

    if config.elixir_bar is not None:
        elixir = own_elixir(config, image)
        print("elixir: cannot be read, so a policy would play nothing" if elixir is None
              else f"elixir: {elixir:.1f}")
    hand_reader = _hand_reader(config, print)
    if hand_reader is not None:
        reading = hand_reader.read(image, _card_slots(config, image))
        shown = ", ".join("(empty)" if c == "" else c or "?" for c in reading.cards)
        print(f"hand: {shown}; next: {reading.next_card or '?'}")
    arena_reader, homography = _arena_reader(config, print), None
    try:
        homography = config.homography()
    except ValueError as error:     # too few anchors, or some that contradict each other
        print(f"{error}\nRun --calibrate for new homography_anchors.")
    if arena_reader is not None and homography is not None:
        _diagnose_arena(arena_reader, image, homography.scaled_to(config.reference_size, image.size),
                        out_path.with_stem(out_path.stem + "_arena"))


def _diagnose_arena(reader, image, homography, out_path: Path) -> None:
    from src.live.learned.draw import annotate

    seen = reader.read(image, homography, 0.0)
    for unit in sorted(seen.units, key=lambda u: -u.tile_y):
        print(f"{'theirs' if unit.hostile else 'ours':7}{unit.card or 'unknown':22}"
              f"tile ({unit.tile_x:4.1f}, {unit.tile_y:4.1f})  health {unit.hp_fraction:.0%}")
    for (hostile, kind), bar in seen.tower_bars.items():
        health = ("no bar seen" if not bar.seen else "bar cannot be read"
                  if bar.hp_fraction is None else f"health {bar.hp_fraction:.0%}")
        print(f"{'theirs' if hostile else 'ours':7}{kind:22}{health}")
    annotate(seen).save(out_path)
    print(f"What was found in the arena -> {out_path}\n"
          "Its thin lines must lie on the seams between the floor tiles, the river "
          "must lie between the two bright lines, and every princess tower that still "
          "stands must be listed above with its health. (A king shows no bar until "
          "he is hit or wakes up.) If not, run --calibrate.")


def calibrate(config: LiveConfig, device: LiveDevice, captures: int = 8) -> None:
    """Find the arena on screen and print the `homography_anchors` for it."""
    from src.live.learned.calibrate import find_arena
    from src.live.learned.unitnet import load_unitnet
    from src.simulator.cards import load_arena

    if not Path(config.unit_weights).exists():
        raise SystemExit(f"This needs the unit detector at {config.unit_weights}. "
                         "docs/VISION.md says where it comes from.")
    net = load_unitnet(config.unit_weights)
    print(f"Taking {captures} captures. Keep the match on screen.")
    images = []
    for _ in range(captures):
        images.append(device.screenshot())
        time.sleep(1.0)
    images = [i for i in images if i.size == images[-1].size]
    found = find_arena(net, images)
    if found is None:
        raise SystemExit("Could not find the arena. Run this during a match, in its "
                         "first minutes, while all towers still stand.")
    if not found.exact:
        print("The floor could not be made out, so this is only right to about a tile. "
              "Better try again in another arena.")
    print("Put these into your config in place of the entries with the same names:\n\n"
          "  homography_anchors:")
    for name, point in found.anchors(load_arena(), images[-1].size, config.reference_size).items():
        print(f"    {name + ':':22} {point}")
    bar = _elixir_bar(config.card_slots)
    print(f"  elixir_bar: {bar}")
    if own_elixir(replace(config, elixir_bar=Rect(*bar)), images[-1]) is None:
        print("\nNo elixir can be read there. Are card_slots the middles of the four cards?")
    print("\nThen check them with --diagnose.")


def _elixir_bar(card_slots) -> list[int]:
    """Where the elixir bar is: the game draws the hand to fixed proportions, so
    it follows from the middles of the first and the last card. Only the rows in
    the middle of the bar are taken; its height varies a little between screens."""
    (x, y), step = card_slots[0], (card_slots[3][0] - card_slots[0][0]) / 3.0
    left, right = round(x - 0.234 * step), round(x + 3.51 * step)
    top, bottom = round(y + 0.74 * step), round(y + 0.89 * step)
    return [left, top, right - left, bottom - top]


def enroll_hand(config: LiveConfig, device: LiveDevice, ask=input) -> None:
    """Watch the hand for one match, then ask for the name of every card seen."""
    from src.live.hand import HandReader, collect, save_named

    deck, folder = config.eight_cards(), Path(config.hand_pictures)
    if len(set(deck)) != 8:
        raise SystemExit("List the eight cards you play under `deck` in the config first.")
    print("Play one match as usual. This watches your four card slots and stops when "
          "the match ends, or on Ctrl+C once all eight cards have been in your hand. "
          "A card that can evolve must also be seen in its evolved look, so play it "
          "often enough; later, give both pictures the same name.")
    # The bar in the config may still be that of another window. The slots have to be
    # right for this command anyway, and they tell where the bar is.
    config = replace(config, elixir_bar=Rect(*_elixir_bar(config.card_slots)))
    strips, slots = _watch_hand(config, device)
    print(f"Looking for cards in {len(strips)} captures.")
    pictures = collect(strips, slots) if strips else []
    if not pictures:
        raise SystemExit("No cards seen. Check match_indicator and card_slots with --diagnose.")

    folder.mkdir(parents=True, exist_ok=True)
    sheet = folder / "_all.png"
    _numbered(pictures).save(sheet)
    print(f"\nOpen {sheet.resolve()} and say which card is which.\n"
          + "  ".join(f"{i}={card}" for i, card in enumerate(deck, 1)))
    names = []
    for i in range(1, len(pictures) + 1):
        while (answer := ask(f"Picture {i} is (number or name, Enter if it is no card): ").strip()):
            if answer.isdigit() and 1 <= int(answer) <= len(deck):
                answer = deck[int(answer) - 1]
            if answer in deck:
                break
            print("That is not in your deck.")
        names.append(answer)
    save_named(pictures, names, folder)
    try:
        HandReader.load(folder, deck)
    except ValueError as missing:
        raise SystemExit(f"There is still {missing}. Run this once more and play them; "
                         "what you named is kept.") from None
    print("All eight cards saved. Check with --diagnose during a match.")


def _watch_hand(config: LiveConfig, device: LiveDevice):
    """(the hand's part of one capture a second, for one match; the slots in it)"""
    strips, slots, size, box, last_seen, failed = [], [], None, None, None, 0
    try:
        while failed < 10:
            try:
                image, now = device.screenshot(), time.monotonic()
            except (RuntimeError, OSError) as error:    # minimised for a moment
                print(f"No capture: {error}")
                failed += last_seen is not None     # the game may be opened only later
                time.sleep(1.0)
                continue
            failed = 0
            if match_on_screen(config, image, already=last_seen is not None):
                last_seen = now
                if size is None:
                    size, points = image.size, _card_slots(config, image)
                    apart = (points[-1][0] - points[0][0]) / (len(points) - 1)
                    x, y = points[0][0] - apart, points[0][1] - apart
                    box = tuple(round(v) for v in (x, y, points[-1][0] + apart, y + 2 * apart))
                    slots = [(px - box[0], py - box[1]) for px, py in points]
                if image.size == size:
                    strips.append(image.crop(box))
            elif last_seen is not None and now - last_seen > config.match_end_seconds:
                break
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    return strips, slots


def _numbered(pictures):
    """All pictures in one, each with its number."""
    from PIL import Image, ImageDraw

    width, height = max(p.width for p in pictures), max(p.height for p in pictures)
    columns = min(len(pictures), 6)
    rows = -(-len(pictures) // columns)
    sheet = Image.new("RGB", (columns * (width + 10), rows * (height + 26)), (30, 30, 30))
    draw = ImageDraw.Draw(sheet)
    for i, picture in enumerate(pictures):
        x, y = i % columns * (width + 10) + 5, i // columns * (height + 26)
        draw.text((x, y + 6), str(i + 1), fill=(255, 255, 255))
        sheet.paste(picture, (x, y + 20))
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(description="Play an already-running Clash Royale match through a calibrated display.")
    parser.add_argument("--config", type=Path, default=Path("configs/live_play.yaml"))
    parser.add_argument("--armed", action="store_true", help="Send clicks/taps to the configured target.")
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="Capture one screenshot, print everything read from it, save it, and exit.",
    )
    parser.add_argument("--diagnose-out", type=Path, default=Path("live_diagnostic.png"))
    parser.add_argument("--calibrate", action="store_true",
                        help="Find the arena on screen during a match, print the "
                             "homography_anchors for the config, and exit.")
    parser.add_argument("--enroll-hand", action="store_true",
                        help="Take pictures of your eight cards during a match, "
                             "ask for their names, and exit.")
    parser.add_argument("--guess-hand", action="store_true",
                        help="Without pictures of your cards, let the policy play "
                             "on a hand guessed from the deck order. Usually wrong.")
    parser.add_argument("--viz-port", type=int, default=None,
                        help="serve the 3D viewer on this port and mirror the "
                             "runner's output into its terminal pane "
                             "(http://localhost:PORT)")
    parser.add_argument("--viz-host", default="127.0.0.1",
                        help="bind address for --viz-port; loopback by default")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="play with this trained `human`-tier policy "
                             "(like decision_mode: policy with this checkpoint "
                             "in the config)")
    args = parser.parse_args()
    if not args.config.exists():
        raise SystemExit(f"There is no {args.config}. Copy configs/live_play.example.yaml "
                         "to that name and set it up as docs/LIVE_WORKFLOW.md says.")
    setting_up = args.diagnose or args.calibrate or args.enroll_hand
    config = load_live_config(args.config, setting_up, args.checkpoint)
    device: LiveDevice
    if config.transport == "desktop":
        device = WindowsDesktopDevice(config.desktop_capture, config.window_title)
    else:
        device = ADBDevice(config.adb_path or "adb", config.device_serial)
    if args.diagnose:
        diagnose(config, device, args.diagnose_out)
        return
    if args.calibrate:
        calibrate(config, device)
        return
    if args.enroll_hand:
        enroll_hand(config, device)
        return
    log = print
    if args.viz_port:
        viz.start_server(args.viz_port, args.viz_host,
                         mode_note=f"streaming from live bridge "
                                   f"({'armed' if args.armed else 'observing'})",
                         activity="live")
        log = telemetry.TeeLogger()

    driver, arena_reader, hand_reader = _build_driver(config, log), None, None
    if driver is not None:
        # No-op unless --viz-port opened a viewer. With one, the 3D graph
        # animates from the same forward passes that choose the real taps.
        viz.attach_live_driver(driver, label="live policy")
        arena_reader = _arena_reader(config, log, driver.shadow.cards)
        hand_reader = _hand_reader(config, log)
        if hand_reader is None and not args.guess_hand:
            raise SystemExit("The policy needs to know the hand. Run --enroll-hand "
                             "during a match first, or pass --guess-hand.")

    runner = LiveMatchRunner(config, device, armed=args.armed, log=log, driver=driver,
                             arena_reader=arena_reader, hand_reader=hand_reader)
    runner.run_forever()


def _card_slots(config, image) -> list[tuple[int, int]]:
    return [scaled_point(config, p, image.size) for p in config.card_slots]


def _hand_reader(config, log):
    """Reads the hand by the pictures `--enroll-hand` took, or None without them."""
    from src.live.hand import HandReader

    try:
        return HandReader.load(Path(config.hand_pictures), config.eight_cards())
    except (ValueError, OSError) as error:
        log(f"The hand cannot be read: {error}")
        return None


def _arena_reader(config, log, cards=None):
    """The trained arena reader, or None while its weights are not there."""
    missing = [p for p in (config.unit_weights, config.card_weights) if not Path(p).exists()]
    if missing:
        log(f"No arena models at {', '.join(missing)}: units are looked for by the "
            "colour of their health bars instead, which misses most of them.")
        return None
    from src.live.learned.reader import ArenaReader
    from src.simulator.cards import load_cards

    return ArenaReader.load(config.unit_weights, config.card_weights, cards or load_cards(),
                            config.eight_cards())


def _build_driver(config, log):
    """Load the policy that will drive live play, or None for the heuristics."""
    if config.decision_mode != "policy":
        return None

    from src.agent.lookahead import Lookahead
    from src.agent.selfplay import checkpoint_card_levels, load_checkpoint
    from src.live.bridge import PolicyDriver
    from src.simulator.cards import load_arena, load_cards
    from src.simulator.levels import describe, scale_arena, scale_cards

    checkpoint = Path(config.checkpoint)
    if not checkpoint.exists():
        raise SystemExit(f"There is no trained policy at {checkpoint}.")
    net, card_names = load_checkpoint(checkpoint)
    # Card levels come from the checkpoint, not the live config: the policy
    # learned breakpoints at the levels it trained on, and running it against
    # a differently-levelled collection would silently be a different game.
    levels = checkpoint_card_levels(checkpoint)
    log(f"Loaded {checkpoint} ({net.config.tier} tier); {describe(levels)}")
    cards = scale_cards(load_cards(), levels)
    arena = scale_arena(load_arena(), levels)

    deck = config.eight_cards()
    # With what the reader sees, looking 12 seconds ahead chose better moves than the
    # teacher's 6. How often it guesses the enemy's hand depends on how fast this computer is.
    look = Lookahead(horizon=12.0, guesses=4, seconds=0.3) if config.look_ahead else None
    driver = PolicyDriver(net, card_names, cards, arena, deck, lookahead=look)
    log(f"Policy driving live play with deck: {', '.join(deck)}")
    if config.look_ahead:
        log("Moves are tried out in the simulator before one is played (look_ahead).")
    return driver


if __name__ == "__main__":
    main()
