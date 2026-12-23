//! Xbox 360 system languages (`XamGetLanguage` / `XGetLanguage`) and country codes
//! (`XCONFIG_USER_COUNTRY` in `ExGetXConfigSetting`).

/// Languages recognized by Xbox 360 titles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum XboxLanguage {
    English,
    Japanese,
    German,
    French,
    Spanish,
    Italian,
    Korean,
    TraditionalChinese,
    Portuguese,
    SimplifiedChinese,
    Polish,
    Russian,
    Dutch,
}

impl XboxLanguage {
    /// All languages in canonical display order.
    pub const ALL: &[Self] = &[
        Self::English,
        Self::Spanish,
        Self::French,
        Self::German,
        Self::Italian,
        Self::Portuguese,
        Self::Japanese,
        Self::Korean,
        Self::Dutch,
        Self::Polish,
        Self::Russian,
        Self::SimplifiedChinese,
        Self::TraditionalChinese,
    ];

    /// Xbox 360 `X_LANGUAGE_*` numeric identifier returned by `XamGetLanguage` / `XGetLanguage`.
    pub const fn xam_id(self) -> u32 {
        match self {
            Self::English => 1,
            Self::Japanese => 2,
            Self::German => 3,
            Self::French => 4,
            Self::Spanish => 5,
            Self::Italian => 6,
            Self::Korean => 7,
            Self::TraditionalChinese => 8,
            Self::Portuguese => 9,
            Self::SimplifiedChinese => 10,
            Self::Polish => 11,
            Self::Russian => 12,
            // Xbox 360 has no dedicated X_LANGUAGE_DUTCH constant in early XDKs (English + NL country
            // or ID 13 depending on title); 13 is handled by Xenia's extended table and NL country 67.
            Self::Dutch => 13,
        }
    }

    /// Default Xbox 360 `XCONFIG_USER_COUNTRY` byte matching this language, as Xenia's
    /// `XOnlineCountry`. Kinect Sports builds its culture ("es-ES") from language and country.
    pub const fn default_country(self) -> u8 {
        match self {
            Self::English => 103,            // United States
            Self::Japanese => 53,            // Japan
            Self::German => 24,              // Germany
            Self::French => 34,              // France
            Self::Spanish => 31,             // Spain
            Self::Italian => 50,             // Italy
            Self::Korean => 56,              // Korea
            Self::TraditionalChinese => 101, // Taiwan
            Self::Portuguese => 13,          // Brazil
            Self::SimplifiedChinese => 20,   // China
            Self::Polish => 82,              // Poland
            Self::Russian => 88,             // Russian Federation
            Self::Dutch => 74,               // Netherlands
        }
    }

    /// Short stable config key persisted in `xenrust_launcher.ini` and passed to `--lang`.
    pub const fn code(self) -> &'static str {
        match self {
            Self::English => "en",
            Self::Japanese => "ja",
            Self::German => "de",
            Self::French => "fr",
            Self::Spanish => "es",
            Self::Italian => "it",
            Self::Korean => "ko",
            Self::TraditionalChinese => "zh-TW",
            Self::Portuguese => "pt",
            Self::SimplifiedChinese => "zh-CN",
            Self::Polish => "pl",
            Self::Russian => "ru",
            Self::Dutch => "nl",
        }
    }

    /// Native / localized display label for the launcher UI.
    pub const fn label(self, spanish_ui: bool) -> &'static str {
        if spanish_ui {
            match self {
                Self::English => "Inglés (English)",
                Self::Japanese => "Japonés (日本語)",
                Self::German => "Alemán (Deutsch)",
                Self::French => "Francés (Français)",
                Self::Spanish => "Español",
                Self::Italian => "Italiano",
                Self::Korean => "Coreano (한국어)",
                Self::TraditionalChinese => "Chino Tradicional",
                Self::Portuguese => "Portugués (Português)",
                Self::SimplifiedChinese => "Chino Simplificado",
                Self::Polish => "Polaco (Polski)",
                Self::Russian => "Ruso (Русский)",
                Self::Dutch => "Neerlandés (Nederlands)",
            }
        } else {
            match self {
                Self::English => "English",
                Self::Japanese => "Japanese (日本語)",
                Self::German => "German (Deutsch)",
                Self::French => "French (Français)",
                Self::Spanish => "Spanish (Español)",
                Self::Italian => "Italian (Italiano)",
                Self::Korean => "Korean (한국어)",
                Self::TraditionalChinese => "Traditional Chinese",
                Self::Portuguese => "Portuguese (Português)",
                Self::SimplifiedChinese => "Simplified Chinese",
                Self::Polish => "Polish (Polski)",
                Self::Russian => "Russian (Русский)",
                Self::Dutch => "Dutch (Nederlands)",
            }
        }
    }

    /// Parses an Xbox 360 numeric language ID (`1..=13`).
    pub const fn from_xam_id(id: u32) -> Option<Self> {
        match id {
            1 => Some(Self::English),
            2 => Some(Self::Japanese),
            3 => Some(Self::German),
            4 => Some(Self::French),
            5 => Some(Self::Spanish),
            6 => Some(Self::Italian),
            7 => Some(Self::Korean),
            8 => Some(Self::TraditionalChinese),
            9 => Some(Self::Portuguese),
            10 => Some(Self::SimplifiedChinese),
            11 => Some(Self::Polish),
            12 => Some(Self::Russian),
            13 => Some(Self::Dutch),
            _ => None,
        }
    }

    /// Parses a language code, folder name, LCID, or numeric Xbox language ID.
    pub fn parse(spec: &str) -> Option<Self> {
        let s = spec.trim().to_ascii_lowercase().replace('_', "-");
        if let Ok(id) = s.parse::<u32>()
            && let Some(lang) = Self::from_xam_id(id)
        {
            return Some(lang);
        }
        match s.as_str() {
            "en" | "en-us" | "en-gb" | "en-au" | "en-ca" | "eng" | "english" | "1033" | "2057"
            | "3081" => Some(Self::English),
            "ja" | "jp" | "ja-jp" | "jpn" | "japanese" | "1041" => Some(Self::Japanese),
            "de" | "de-de" | "de-at" | "de-ch" | "ger" | "deu" | "german" | "1031" => {
                Some(Self::German)
            }
            "fr" | "fr-fr" | "fr-ca" | "fr-be" | "fre" | "fra" | "french" | "1036" | "3084" => {
                Some(Self::French)
            }
            "es" | "es-es" | "es-mx" | "es-la" | "es-419" | "spa" | "spanish" | "2058" | "3082" => {
                Some(Self::Spanish)
            }
            "it" | "it-it" | "ita" | "italian" | "1040" => Some(Self::Italian),
            "ko" | "kr" | "ko-kr" | "kor" | "korean" | "1042" => Some(Self::Korean),
            "zh-tw" | "zh-hk" | "zh-hant" | "cht" | "1028" => Some(Self::TraditionalChinese),
            "pt" | "pt-br" | "pt-pt" | "por" | "portuguese" | "1046" | "2070" => {
                Some(Self::Portuguese)
            }
            "zh" | "zh-cn" | "zh-sg" | "zh-hans" | "chs" | "chi" | "chinese" | "2052" => {
                Some(Self::SimplifiedChinese)
            }
            "pl" | "pl-pl" | "pol" | "polish" | "1045" => Some(Self::Polish),
            "ru" | "ru-ru" | "rus" | "russian" | "1049" => Some(Self::Russian),
            "nl" | "nl-nl" | "nl-be" | "dut" | "nld" | "dutch" | "1043" => Some(Self::Dutch),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_xbox_ids_codes_and_lcids() {
        assert_eq!(XboxLanguage::parse("es"), Some(XboxLanguage::Spanish));
        assert_eq!(XboxLanguage::parse("es-mx"), Some(XboxLanguage::Spanish));
        assert_eq!(XboxLanguage::parse("3082"), Some(XboxLanguage::Spanish));
        assert_eq!(XboxLanguage::parse("5"), Some(XboxLanguage::Spanish));
        assert_eq!(XboxLanguage::parse("pt-br"), Some(XboxLanguage::Portuguese));
        assert_eq!(XboxLanguage::parse("jp"), Some(XboxLanguage::Japanese));
        assert_eq!(XboxLanguage::parse("kr"), Some(XboxLanguage::Korean));
        assert_eq!(XboxLanguage::Spanish.xam_id(), 5);
        // Xenia's XOnlineCountry: 88 is the Russian Federation, not Spain.
        let countries = [
            (XboxLanguage::English, 103),
            (XboxLanguage::Spanish, 31),
            (XboxLanguage::French, 34),
            (XboxLanguage::German, 24),
            (XboxLanguage::Japanese, 53),
            (XboxLanguage::Russian, 88),
        ];
        for (lang, country) in countries {
            assert_eq!(lang.default_country(), country, "{lang:?}");
        }
    }
}
