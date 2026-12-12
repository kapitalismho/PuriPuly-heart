from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace

from puripuly_heart.core.readings import (
    ReadingAnnotation,
    ReadingService,
    ReadingSignature,
    ReadingSubscription,
)
from puripuly_heart.domain.readings import ReadingContext

from .protocol import OverlayPresentationBlock
from .state import OverlayPresentationEntry, PeerFragmentRegistration


@dataclass(frozen=True, slots=True)
class _Line:
    start: int
    end: int
    omissions: tuple[tuple[int, int], ...]

    def kept_ranges(self) -> Iterator[tuple[int, int]]:
        start = self.start
        for left, right in self.omissions:
            if start < left:
                yield start, left
            start = right
        yield start, self.end

    def display_text(self, text: str) -> str:
        if not self.omissions:
            return text[self.start : self.end]
        return "".join(text[a:b] for a, b in self.kept_ranges())

    def project(self, annotation: ReadingAnnotation, display_text: str) -> ReadingAnnotation | None:
        try:
            if not self.omissions:
                fragment = annotation.fragment(self.start, self.end)
            else:
                spans = []
                offset = 0
                for start, end in self.kept_ranges():
                    piece = annotation.fragment(start, end)
                    spans.extend(
                        replace(span, start=span.start + offset, end=span.end + offset)
                        for span in piece.spans
                    )
                    offset += end - start
                fragment = ReadingAnnotation(display_text, tuple(spans))
        except ValueError:
            # A stock line's whitespace trimming can cut a composed grapheme.
            return None
        return fragment if any(span.reading for span in fragment.spans) else None


@dataclass(slots=True)
class _View:
    line: _Line
    # None denotes an ineligible range. An eligible but still pending line
    # already has its real display text for the shaped renderer.
    text: str | None
    annotation: ReadingAnnotation | None = None
    projected: bool = False


@dataclass(slots=True)
class _Binding:
    revision: int
    text: str
    context: ReadingContext
    generation: int
    signature: ReadingSignature | None
    complete: ReadingAnnotation | None = None
    subscription: ReadingSubscription | None = None
    views: dict[tuple[str, bool], _View] = field(default_factory=dict)


class PresenterReadings:
    def __init__(self) -> None:
        self._bindings: dict[tuple[str, bool], _Binding] = {}

    def retain(self, current: set[tuple[str, bool]]) -> None:
        for key, binding in tuple(self._bindings.items()):
            for obsolete in binding.views.keys() - current:
                del binding.views[obsolete]
            if not binding.views:
                if binding.subscription is not None:
                    binding.subscription.cancel()
                del self._bindings[key]

    def _view(
        self,
        service: ReadingService,
        *,
        parent: str,
        translated: bool,
        occupant: str,
        revision: int,
        text: str,
        context: ReadingContext,
        line: _Line,
        current: set[tuple[str, bool]],
        repaint: Callable[[], None],
    ) -> _View:
        # One current full conversion per logical caption/semantic role. Multiple
        # visible occupants (or the same one after repartition) project it locally.
        key = parent, translated
        binding = self._bindings.get(key)
        new_input = binding is None or (
            binding.revision != revision or binding.text != text or binding.context != context
        )
        refresh = new_input or binding.generation != service.generation
        if refresh:
            signature = service.signature(text, context)
            if new_input or signature != binding.signature:
                if binding is not None and binding.subscription is not None:
                    binding.subscription.cancel()
                binding = self._bindings[key] = _Binding(
                    revision, text, context, service.generation, signature
                )
            else:
                binding.generation = service.generation

        view_key = occupant, translated
        current.add(view_key)
        view = binding.views.get(view_key)
        new_view = view is None or view.line != line
        if new_view:
            eligible = binding.signature is not None and (
                (line.start == 0 and line.end == len(text))
                or service.eligible(text, context, start=line.start, end=line.end)
            )
            view = binding.views[view_key] = _View(
                line, line.display_text(text) if eligible else None
            )
        if view.text is None:
            return view

        if binding.complete is None and binding.subscription is None and (refresh or new_view):
            binding.complete = service.lookup(text, context)
            if binding.complete is None:

                def ready(result: ReadingAnnotation) -> None:
                    if (
                        self._bindings.get(key) is binding
                        and service.signature(text, context) == binding.signature
                    ):
                        binding.subscription = None
                        binding.complete = result
                        repaint()

                binding.subscription = service.subscribe(text, context, ready)
        if not view.projected and binding.complete is not None:
            view.annotation = line.project(binding.complete, view.text)
            view.projected = True
        return view

    def project(
        self,
        service: ReadingService,
        block: OverlayPresentationBlock,
        entry: OverlayPresentationEntry,
        *,
        show_translation: bool,
        current: set[tuple[str, bool]],
        repaint: Callable[[], None],
    ) -> OverlayPresentationBlock:
        parent = entry.parent if isinstance(entry, PeerFragmentRegistration) else entry
        peer = block.channel == "peer"
        changes = {}
        for secondary in (False, True):
            label = "secondary" if secondary else "primary"
            displayed = getattr(block, f"{label}_text")
            translated = (not secondary and not block.peer_primary_is_source) if peer else secondary
            readable = parent.translation_readable if translated else parent.source_readable
            alias = None
            view = None
            live_preview = block.block_variant == "active_peer" or (
                block.block_variant == "active_self" and not parent.source_closed
            )
            if (
                displayed
                and readable
                and (not secondary or block.secondary_enabled)
                and not live_preview
            ):
                text = parent.translation_text if translated else parent.original_text
                pos = entry.peer_translation_index if translated else entry.peer_source_index
                fragment = None
                if (
                    peer
                    and parent.peer_partition_is_source != translated
                    and pos is not None
                    and pos < len(parent.peer_fragment_sources)
                    and parent.peer_partition_text == text
                    and displayed == parent.peer_fragment_sources[pos].text
                ):
                    fragment = parent.peer_fragment_sources[pos]
                    start, end = fragment.start, fragment.end
                elif displayed == text.strip():
                    start = len(text) - len(text.lstrip())
                    end = start + len(displayed)
                else:
                    start = end = 0
                if start < end:
                    context = (
                        ReadingContext(
                            target_language=parent.reading_target_language
                            or parent.translation_language
                            or ""
                        )
                        if translated
                        else parent.reading_context
                    )
                    view = self._view(
                        service,
                        parent=parent.block_id,
                        translated=translated,
                        occupant=block.id,
                        revision=parent.last_updated_seq,
                        text=text,
                        context=context,
                        line=_Line(start, end, fragment.omissions if fragment else ()),
                        current=current,
                        repaint=repaint,
                    )
                    if fragment is not None and view.text != displayed:
                        alias = view.text
            for suffix, value in (
                ("reading_text", alias),
                ("reading_eligible", view is not None and view.text is not None),
                ("readings", view.annotation if view else None),
            ):
                field = f"{label}_{suffix}"
                if getattr(block, field) != value:
                    changes[field] = value
        if not peer and not block.secondary_text:
            eligible = changes.get("primary_reading_eligible", block.primary_reading_eligible)
            reserve = show_translation and not (eligible and parent.translation_expected is False)
            if reserve != block.secondary_enabled:
                changes["secondary_enabled"] = reserve
        return replace(block, **changes) if changes else block
