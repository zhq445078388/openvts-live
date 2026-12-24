"""Reusable widgets for the OpenVTS-Live desktop shell."""

from openvts_live.ui.widgets.agent_guide_card import AgentGuideCard
from openvts_live.ui.widgets.asset_dialogs import (
    PersonaEditDialog,
    PersonaWizardDialog,
    PresetEditDialog,
    VaultInspectorDialog,
    VaultWizardDialog,
    VoiceEditDialog,
    VoiceMixerPanel,
    VoiceWizardDialog,
)
from openvts_live.ui.widgets.avatar_mirror import AvatarMirrorWidget
from openvts_live.ui.widgets.card_gallery import (
    AddAssetCardWidget,
    AssetCardWidget,
    CardGalleryWidget,
    FlowLayout,
)
from openvts_live.ui.widgets.copy_dialog import CopyAssetDialog
from openvts_live.ui.widgets.mbti_sliders import MBTISlidersWidget
from openvts_live.ui.widgets.mini_wizards import (
    MiniWizardDialog,
    PersonaMiniWizardDialog,
    VaultMiniWizardDialog,
    VoiceMiniWizardDialog,
)
from openvts_live.ui.widgets.persona_editor import PersonaEditorWidget
from openvts_live.ui.widgets.running_view import RunningViewWidget
from openvts_live.ui.widgets.settings_dialog import SettingsDialog
from openvts_live.ui.widgets.vault_picker import LongTermVaultPickerWidget
from openvts_live.ui.widgets.voice_picker import (
    TrackVoicePickerDialog,
    VoiceMixerDialog,
    VoicePickerWidget,
)
from openvts_live.ui.widgets.wizard import PresetWizardWidget

__all__ = [
    "AddAssetCardWidget",
    "AgentGuideCard",
    "AssetCardWidget",
    "AvatarMirrorWidget",
    "CardGalleryWidget",
    "CopyAssetDialog",
    "FlowLayout",
    "LongTermVaultPickerWidget",
    "MBTISlidersWidget",
    "MiniWizardDialog",
    "PersonaEditDialog",
    "PersonaEditorWidget",
    "PersonaMiniWizardDialog",
    "PersonaWizardDialog",
    "PresetEditDialog",
    "PresetWizardWidget",
    "RunningViewWidget",
    "SettingsDialog",
    "TrackVoicePickerDialog",
    "VaultInspectorDialog",
    "VaultMiniWizardDialog",
    "VaultWizardDialog",
    "VoiceEditDialog",
    "VoiceMiniWizardDialog",
    "VoiceMixerDialog",
    "VoiceMixerPanel",
    "VoicePickerWidget",
    "VoiceWizardDialog",
]
