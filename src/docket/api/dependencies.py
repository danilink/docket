"""What an endpoint can ask for. FastAPI resolves it on every request."""

from typing import Annotated

from fastapi import Depends, Request

from docket.assistant import HistoryAnswerer
from docket.check_log import ShadowRunner, Watch
from docket.extraction import Extractor, Repairer
from docket.intake import ImageReader
from docket.matching import SkuMatcher
from docket.pending import PendingQueue
from docket.settings import Settings


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_extractor(request: Request) -> Extractor:
    extractor: Extractor = request.app.state.extractor
    return extractor


SettingsDep = Annotated[Settings, Depends(get_settings)]
ExtractorDep = Annotated[Extractor, Depends(get_extractor)]


def get_repairer(request: Request) -> Repairer | None:
    repairer: Repairer | None = request.app.state.repairer
    return repairer


RepairerDep = Annotated[Repairer | None, Depends(get_repairer)]


def get_viewer(request: Request) -> ImageReader:
    viewer: ImageReader = request.app.state.viewer
    return viewer


ViewerDep = Annotated[ImageReader, Depends(get_viewer)]


def get_matcher(request: Request) -> SkuMatcher | None:
    matcher: SkuMatcher | None = request.app.state.matcher
    return matcher


MatcherDep = Annotated[SkuMatcher | None, Depends(get_matcher)]


def get_assistant(request: Request) -> HistoryAnswerer | None:
    assistant: HistoryAnswerer | None = request.app.state.assistant
    return assistant


AssistantDep = Annotated[HistoryAnswerer | None, Depends(get_assistant)]


def get_watch(request: Request) -> Watch:
    watch: Watch = request.app.state.watch
    return watch


WatchDep = Annotated[Watch, Depends(get_watch)]


def get_shadow(request: Request) -> ShadowRunner | None:
    shadow: ShadowRunner | None = request.app.state.shadow
    return shadow


ShadowDep = Annotated[ShadowRunner | None, Depends(get_shadow)]


def get_pending(request: Request) -> PendingQueue | None:
    pending: PendingQueue | None = request.app.state.pending
    return pending


PendingDep = Annotated[PendingQueue | None, Depends(get_pending)]
