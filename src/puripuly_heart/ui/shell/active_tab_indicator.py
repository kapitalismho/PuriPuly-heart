import flet as ft

from puripuly_heart.ui.theme import COLOR_PRIMARY


class ActiveTabIndicator:
    def __init__(self, tabs: ft.Row, *, tab_count: int, selected: int) -> None:
        self.target = ft.Container(
            expand=True,
            offset=ft.Offset(selected, 0),
            animate_offset=ft.Animation(230, ft.AnimationCurve.EASE_OUT_CUBIC),
            padding=ft.Padding.symmetric(horizontal=16),
            content=ft.Container(bgcolor=COLOR_PRIMARY, border_radius=2),
        )
        self.bar = ft.Stack(
            controls=[
                tabs,
                ft.TransparentPointer(
                    left=0,
                    right=0,
                    top=0,
                    height=3,
                    content=ft.Row(
                        controls=[
                            self.target,
                            *(ft.Container(expand=True) for _ in range(tab_count - 1)),
                        ],
                        spacing=0,
                    ),
                ),
            ],
            fit=ft.StackFit.EXPAND,
        )

    def select(self, index: int) -> None:
        self.target.offset = ft.Offset(index, 0)
