"""Prompt template manager for playlist generation"""
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any

import yaml

from src.config import Paths
from src.core.models import PlaylistContext
from src.core.models import ActivityType, MoodType


@dataclass
class PromptComponents:
    """Components that make up a complete prompt"""
    system_prompt: str
    main_prompt: str
    quality_instructions: str
    format_instructions: str
    template_name: str
    confidence_score: float


class PromptTemplateManager:
    """Manages prompt templates and generates prompts from context"""

    def __init__(self, template_path: Path = None):
        """Initialize with template file"""
        if template_path is None:
            template_path = Paths.PROMPTS_YAML

        self.template_path = template_path
        self.templates = self._load_templates()

    def _load_templates(self) -> Dict[str, Any]:
        """Load templates from YAML file"""
        if not self.template_path.exists():
            raise FileNotFoundError(f"Template file not found: {self.template_path}")

        with open(self.template_path, 'r') as f:
            templates = yaml.safe_load(f)

        print(f"Loaded prompt templates from {self.template_path}")
        return templates

    def generate_prompt(
            self,
            context: PlaylistContext,
            song_count: int = 20
    ) -> PromptComponents:
        """Generate a complete prompt from parsed context"""

        # Select appropriate template based on context
        template_name = self._select_template(context)

        # Get template components
        base_template = self.templates['base_templates'][template_name]

        # Build prompt variables
        variables = self._build_prompt_variables(context, song_count)

        # Get system prompt
        system_prompt = self._get_system_prompt(context)

        # Get quality instructions
        quality_instructions = self._build_quality_instructions(context)

        # Get format instructions
        format_instructions = self._get_format_instructions(context)

        # Build the main prompt
        main_prompt = self._render_template(
            base_template['prompt'],
            variables,
            quality_instructions,
            format_instructions
        )

        return PromptComponents(
            system_prompt=system_prompt,
            main_prompt=main_prompt,
            quality_instructions=quality_instructions,
            format_instructions=format_instructions,
            template_name=template_name,
            confidence_score=context.confidence_score
        )

    def _select_template(self, context: PlaylistContext) -> str:
        """Select the most appropriate template based on context"""

        # Check selection rules
        for rule in self.templates.get('selection_rules', []):
            if self._evaluate_rule(rule['condition'], context):
                return rule['template']

        # Default selection based on confidence and activity
        if context.confidence_score >= 0.8:
            if context.activity == ActivityType.WORKING:
                return 'focused_work_playlist'
            else:
                return 'standard_playlist'
        elif context.confidence_score < 0.6:
            return 'discovery_playlist'
        else:
            return 'standard_playlist'

    def _evaluate_rule(self, condition: str, context: PlaylistContext) -> bool:
        """Evaluate a selection rule condition"""
        # Build evaluation context
        eval_context = {
            'confidence': context.confidence_score,
            'activity': context.activity.value if context.activity else None,
            'prompt': context.original_prompt.lower(),
            'mood': context.primary_mood.value if context.primary_mood else None
        }

        try:
            # Safe evaluation of condition
            # In production, use a proper expression parser
            return eval(condition, {"__builtins__": {}}, eval_context)
        except:
            return False

    def _build_prompt_variables(
            self,
            context: PlaylistContext,
            song_count: int
    ) -> Dict[str, Any]:
        """Build all variables needed for prompt templates"""

        variables = {
            # Basic info
            'song_count': song_count,
            'original_prompt': context.original_prompt,

            # Mood and energy
            'mood_description': self._get_mood_description(context),
            'mood_requirement': self._get_mood_requirement(context),
            'energy_level': f"{context.energy_level:.1f}" if context.energy_level else "0.5",
            'energy_description': self._get_energy_description(context),
            'energy_maintenance': self._get_energy_maintenance(context),

            # Activity and atmosphere
            'activity': context.activity.value if context.activity else "general listening",
            'atmosphere': self._get_atmosphere_description(context),

            # Music preferences
            'genres': self._format_genres(context),
            'genre_exploration': self._get_genre_exploration(context),

            # Vocal preferences
            'vocal_description': self._get_vocal_description(context),

            # Constraints
            'constraint_instructions': self._build_constraint_instructions(context),

            # For emotional journey playlists
            'current_emotional_state': self._get_current_emotional_state(context),
            'desired_emotional_state': self._get_desired_emotional_state(context),
            'emotional_arc_instructions': self._get_emotional_arc(context),

            # Energy progression
            'start_energy': f"{context.energy_level:.1f}" if context.energy_level else "0.5",
            'peak_energy': self._calculate_peak_energy(context),
            'end_energy': self._calculate_end_energy(context),
            'energy_range': self._get_energy_range(context),

            # Mood exploration for discovery playlists
            'mood_exploration': self._get_mood_exploration(context),

            # Era and time
            'era': context.era or "any era",

            # Avoided items
            'avoided_genres': ", ".join(context.exclude_genres) if context.exclude_genres else "none"
        }

        return variables

    def _get_system_prompt(self, context: PlaylistContext) -> str:
        """Select appropriate system prompt"""
        if context.confidence_score < 0.6:
            # Use music psychologist for unclear requests
            return self.templates['system_prompts']['music_psychologist']
        else:
            return self.templates['system_prompts']['expert_curator']

    def _get_mood_description(self, context: PlaylistContext) -> str:
        """Get mood description from templates"""
        if context.primary_mood:
            mood_key = context.primary_mood.value
            if mood_key in self.templates['mood_requirements']:
                return self.templates['mood_requirements'][mood_key]['description']
        return "varied moods"

    def _get_mood_requirement(self, context: PlaylistContext) -> str:
        """Get mood-specific requirement"""
        if context.primary_mood:
            mood_key = context.primary_mood.value
            if mood_key in self.templates['mood_requirements']:
                return self.templates['mood_requirements'][mood_key]['requirement']
        return "match the requested vibe"

    def _get_energy_description(self, context: PlaylistContext) -> str:
        """Convert energy level to descriptive text"""
        if context.energy_level is None:
            return "moderate energy"
        elif context.energy_level < 0.3:
            return "low, calm energy"
        elif context.energy_level < 0.5:
            return "moderate-low energy"
        elif context.energy_level < 0.7:
            return "moderate energy"
        elif context.energy_level < 0.85:
            return "moderate-high energy"
        else:
            return "high, intense energy"

    def _get_energy_maintenance(self, context: PlaylistContext) -> str:
        """Get energy maintenance description"""
        if context.primary_mood:
            mood_key = context.primary_mood.value
            if mood_key in self.templates['mood_requirements']:
                return self.templates['mood_requirements'][mood_key]['energy_maintenance']
        return "consistent energy levels"

    def _get_atmosphere_description(self, context: PlaylistContext) -> str:
        """Build atmosphere description from context"""
        elements = []

        if context.time_context:
            elements.append(f"{context.time_context.value} vibes")

        if context.weather_context:
            elements.append(f"{context.weather_context} atmosphere")

        if context.social_context is not None:
            if context.social_context:
                elements.append("social gathering")
            else:
                elements.append("solitary experience")

        return ", ".join(elements) if elements else "versatile atmosphere"

    def _format_genres(self, context: PlaylistContext) -> str:
        """Format genre list for prompt"""
        if not context.genres:
            return "varied genres"

        if len(context.genres) == 1:
            return context.genres[0]
        elif len(context.genres) == 2:
            return f"{context.genres[0]} and {context.genres[1]}"
        else:
            return ", ".join(context.genres[:-1]) + f", and {context.genres[-1]}"

    def _get_vocal_description(self, context: PlaylistContext) -> str:
        """Get vocal preference description"""
        if context.instrumental_preference is None:
            return "balanced mix of vocal and instrumental"
        elif context.instrumental_preference < 0.3:
            return "primarily vocal tracks"
        elif context.instrumental_preference < 0.7:
            return "mix of vocal and instrumental"
        else:
            return "primarily instrumental or minimal vocals"

    def _build_constraint_instructions(self, context: PlaylistContext) -> str:
        """Build constraint instructions from context"""
        constraints = []

        # Genre exclusions
        if context.exclude_genres:
            constraints.append(
                self.templates['constraint_handlers']['avoid_genres']['instruction'].format(
                    avoided_genres=", ".join(context.exclude_genres)
                )
            )

        # Explicit content
        if context.avoid_explicit:
            constraints.append(
                self.templates['constraint_handlers']['no_explicit']['instruction']
            )

        # Instrumental preference
        if context.instrumental_preference is not None:
            if context.instrumental_preference > 0.8:
                constraints.append(
                    self.templates['constraint_handlers']['instrumental_only']['instruction']
                )
            elif context.instrumental_preference < 0.2:
                constraints.append(
                    self.templates['constraint_handlers']['vocal_heavy']['instruction']
                )

        # Era specific
        if context.era and context.era != "any era":
            constraints.append(
                self.templates['constraint_handlers']['specific_era']['instruction'].format(
                    era=context.era
                )
            )

        # Activity modifiers
        if context.activity:
            activity_key = context.activity.value
            if activity_key in self.templates['activity_modifiers']:
                constraints.append(
                    self.templates['activity_modifiers'][activity_key]['additional_requirements']
                )

        # Avoid characteristics
        if context.avoid_characteristics:
            constraints.append(
                f"Avoid songs that are: {', '.join(context.avoid_characteristics)}"
            )

        return "\n".join(constraints) if constraints else "No specific constraints"

    def _build_quality_instructions(self, context: PlaylistContext) -> str:
        """Build quality control instructions"""
        instructions = []

        # Add diversity requirements
        instructions.append(self.templates['quality_controls']['diversity']['instruction'])

        # Add flow requirements with energy pattern
        energy_flow = "flow naturally" if context.activity != ActivityType.EXERCISING else "build progressively"
        flow_instruction = self.templates['quality_controls']['flow']['instruction'].format(
            energy_flow_pattern=energy_flow
        )
        instructions.append(flow_instruction)

        # Add discovery balance for low confidence
        if context.confidence_score < 0.7:
            instructions.append(self.templates['quality_controls']['discovery']['instruction'])

        return "\n\n".join(instructions)

    def _get_format_instructions(self, context: PlaylistContext) -> str:
        """Get output format instructions"""
        # Use detailed format for most cases
        format_key = 'detailed'

        # Use transition format for complex playlists
        if context.activity == ActivityType.EXERCISING or 'journey' in context.original_prompt.lower():
            format_key = 'with_transitions'

        return self.templates['format_instructions'][format_key].format(
            song_count=20,  # Default
            playlist_title="[Generated Title]"
        )

    def _render_template(
            self,
            template: str,
            variables: Dict[str, Any],
            quality_instructions: str,
            format_instructions: str
    ) -> str:
        """Render template with all variables"""
        # Add quality and format instructions to variables
        variables['quality_instructions'] = quality_instructions
        variables['format_instructions'] = format_instructions

        # Simple string format - in production, use Jinja2
        try:
            return template.format(**variables)
        except KeyError as e:
            print(f"Missing template variable: {e}")
            # Return template with missing variables intact
            return template

    # Helper methods for emotional journey playlists
    def _get_current_emotional_state(self, context: PlaylistContext) -> str:
        """Determine current emotional state from context"""
        if 'breakup' in context.original_prompt.lower():
            return "heartbroken and processing loss"
        elif 'stressed' in context.original_prompt.lower():
            return "anxious and overwhelmed"
        elif context.primary_mood:
            return f"feeling {context.primary_mood.value}"
        return "seeking emotional connection"

    def _get_desired_emotional_state(self, context: PlaylistContext) -> str:
        """Determine desired emotional destination"""
        if 'healing' in context.original_prompt.lower():
            return "peaceful acceptance and hope"
        elif 'motivation' in context.original_prompt.lower():
            return "empowered and energized"
        elif context.secondary_mood:
            return f"feeling {context.secondary_mood.value}"
        return "emotionally balanced and centered"

    def _get_emotional_arc(self, context: PlaylistContext) -> str:
        """Build emotional journey instructions"""
        if 'breakup' in context.original_prompt.lower():
            return """
            Songs 1-5: Acknowledge the pain and loss
            Songs 6-10: Process and reflect on emotions
            Songs 11-15: Find strength and self-worth
            Songs 16-20: Hope and new beginnings
            """
        return """
        Songs 1-5: Connect with current feelings
        Songs 6-10: Gentle transition and exploration
        Songs 11-15: Build toward desired state
        Songs 16-20: Establish new emotional ground
        """

    def _calculate_peak_energy(self, context: PlaylistContext) -> str:
        """Calculate peak energy for journey playlists"""
        if context.activity == ActivityType.EXERCISING:
            return "0.9"
        elif context.energy_level:
            # Peak is typically 20-30% higher than base
            peak = min(1.0, context.energy_level + 0.25)
            return f"{peak:.1f}"
        return "0.7"

    def _calculate_end_energy(self, context: PlaylistContext) -> str:
        """Calculate ending energy"""
        if context.activity == ActivityType.EXERCISING:
            return "0.3"  # Cool down
        elif context.activity == ActivityType.SLEEPING:
            return "0.1"  # Very calm
        elif context.energy_level:
            return f"{context.energy_level:.1f}"
        return "0.5"

    def _get_energy_range(self, context: PlaylistContext) -> str:
        """Get energy exploration range for discovery playlists"""
        if context.energy_level is None:
            return "explore full energy spectrum (0.2 to 0.8)"
        else:
            # Explore ±0.3 around target energy
            min_e = max(0, context.energy_level - 0.3)
            max_e = min(1, context.energy_level + 0.3)
            return f"explore energy range {min_e:.1f} to {max_e:.1f}"

    def _get_mood_exploration(self, context: PlaylistContext) -> str:
        """Get mood exploration instructions for discovery playlists"""
        if context.primary_mood:
            related_moods = {
                MoodType.HAPPY: ["uplifting", "joyful", "energetic"],
                MoodType.SAD: ["melancholic", "reflective", "peaceful"],
                MoodType.FOCUSED: ["calm", "concentrated", "meditative"],
                MoodType.ENERGETIC: ["powerful", "uplifting", "intense"]
            }

            moods = related_moods.get(context.primary_mood, ["varied"])
            return f"explore {', '.join(moods)} moods"

        return "explore diverse emotional territories"

    def _get_genre_exploration(self, context: PlaylistContext) -> str:
        """Get genre exploration instructions"""
        if context.genres:
            return f"center on {', '.join(context.genres)} but explore related styles"
        return "explore across multiple genres to find the right fit"


# Test the template manager
if __name__ == "__main__":
    from src.core.models import PlaylistContext, MoodType, ActivityType

    # Create template manager
    manager = PromptTemplateManager()

    # Test with different contexts
    test_contexts = [
        # High confidence, focused work
        PlaylistContext(
            original_prompt="late night coding session",
            primary_mood=MoodType.FOCUSED,
            activity=ActivityType.WORKING,
            energy_level=0.3,
            genres=["lo-fi", "ambient"],
            instrumental_preference=0.8,
            confidence_score=0.85
        ),

        # Low confidence, discovery needed
        PlaylistContext(
            original_prompt="something interesting",
            confidence_score=0.4,
            genres=["indie", "alternative"],
            energy_level=0.5
        ),

        # Emotional journey
        PlaylistContext(
            original_prompt="music for getting over a breakup and healing",
            primary_mood=MoodType.SAD,
            secondary_mood=MoodType.UPLIFTING,
            confidence_score=0.7,
            genres=["indie", "soul", "alternative"]
        )
    ]

    for i, context in enumerate(test_contexts, 1):
        print(f"\n{'=' * 60}")
        print(f"Test {i}: {context.original_prompt}")
        print(f"{'=' * 60}")

        prompt_components = manager.generate_prompt(context)

        print(f"Template Selected: {prompt_components.template_name}")
        print(f"Confidence: {prompt_components.confidence_score}")

        print(f"System Prompt:")
        print(prompt_components.system_prompt[:200] + "...")

        print(f"Main Prompt Preview:")
        print(prompt_components.main_prompt[:500] + "...")

        print(f"Full prompt length: {len(prompt_components.main_prompt)} characters")
