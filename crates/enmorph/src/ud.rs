//! UD tags of the dictionary: strings are kept once, tags as numbers of strings

use std::fmt;
use std::hash::{Hash, Hasher};

use crate::Error;
use crate::format::Strings;

/// Part of speech and features of Universal Dependencies
#[derive(Clone, Copy)]
pub struct UdTag<'d> {
    strings: &'d Strings,
    /// Part of speech, number of features, pairs of "name, value" - as numbers of strings
    data: &'d [u16],
}

impl<'d> UdTag<'d> {
    fn string(self, number: u16) -> &'d str {
        self.strings.at(usize::from(number))
    }

    /// Part of speech
    pub fn pos(self) -> &'d str {
        self.string(self.data[0])
    }

    /// Features in the alphabetical order without regard to case, as in CoNLL-U: ("Number", "Plur")
    pub fn feats(self) -> impl ExactSizeIterator<Item = (&'d str, &'d str)> {
        self.data[2..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(move |&[name, value]| (self.string(name), self.string(value)))
    }

    /// Value of the feature `name`
    pub fn feat(self, name: &str) -> Option<&'d str> {
        self.feats()
            .find(|&(known, _)| known == name)
            .map(|(_, value)| value)
    }

    /// Features the context model reads, `feats` without `Abbr`: the dictionary knows
    /// abbreviations, the model chooses between their analyses as between those of other words
    pub(crate) fn model_feats(self) -> impl Iterator<Item = (&'d str, &'d str)> {
        self.feats().filter(|&(name, _)| name != "Abbr")
    }

    /// Features in CoNLL-U notation: "Number=Sing|Person=3"
    pub fn feats_string(self) -> String {
        self.feats()
            .map(|(name, value)| format!("{name}={value}"))
            .collect::<Vec<_>>()
            .join("|")
    }
}

impl PartialEq for UdTag<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.pos() == other.pos() && self.feats().eq(other.feats())
    }
}

impl Eq for UdTag<'_> {}

impl Hash for UdTag<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.pos().hash(state);
        self.feats().len().hash(state);
        self.feats().for_each(|feat| feat.hash(state));
    }
}

impl fmt::Debug for UdTag<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UdTag")
            .field("pos", &self.pos())
            .field("feats", &self.feats().collect::<Vec<_>>())
            .finish()
    }
}

/// UD tags of a dictionary
#[derive(Clone)]
pub(crate) struct UdTags {
    strings: Strings,
    /// Start of every tag in `data` and the common end
    bounds: Vec<u32>,
    data: Vec<u16>,
}

impl UdTags {
    /// Tags from a table of strings and tags in a row as numbers of strings
    pub fn read(strings: Strings, data: &[u16]) -> Result<Self, Error> {
        let invalid = |msg: &str| Err(Error::Format(msg.into()));
        let mut bounds = vec![0];
        let mut at = 0;
        while at < data.len() {
            let Some(&count) = data.get(at + 1) else {
                return invalid("a UD tag is truncated");
            };
            let end = at + 2 + 2 * usize::from(count);
            let Some(tag) = data.get(at..end) else {
                return invalid("a UD tag is truncated");
            };
            let known = |&number: &u16| usize::from(number) < strings.len();
            if !known(&tag[0]) || !tag[2..].iter().all(known) {
                return invalid("a UD tag refers outside the table of strings");
            }
            if strings.at(usize::from(tag[0])).is_empty() {
                return invalid("a UD tag without a part of speech");
            }
            bounds.push(end as u32);
            at = end;
        }
        if bounds.len() - 1 > usize::from(u16::MAX) + 1 {
            return invalid("more than 65 536 UD tags");
        }
        Ok(UdTags {
            strings,
            bounds,
            data: data.to_vec(),
        })
    }

    pub fn len(&self) -> usize {
        self.bounds.len() - 1
    }

    pub fn get(&self, number: u16) -> Option<UdTag<'_>> {
        let number = usize::from(number);
        (number < self.len()).then(|| self.tag(number))
    }

    fn tag(&self, number: usize) -> UdTag<'_> {
        let (start, end) = (self.bounds[number], self.bounds[number + 1]);
        UdTag {
            strings: &self.strings,
            data: &self.data[start as usize..end as usize],
        }
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = UdTag<'_>> {
        (0..self.len()).map(|number| self.tag(number))
    }

    /// Number of the tag with the part of speech and the features in CoNLL-U order; a missing tag
    /// is added. `None` if the table is full
    pub fn find_or_add(&mut self, pos: &str, feats: &[(&str, &str)]) -> Option<u16> {
        let found = self
            .iter()
            .position(|tag| tag.pos() == pos && tag.feats().eq(feats.iter().copied()));
        if let Some(number) = found {
            return u16::try_from(number).ok();
        }
        let number = u16::try_from(self.len()).ok()?;
        let mut tag = vec![self.string(pos)?, u16::try_from(feats.len()).ok()?];
        for &(name, value) in feats {
            tag.extend([self.string(name)?, self.string(value)?]);
        }
        self.data.extend(tag);
        self.bounds.push(u32::try_from(self.data.len()).ok()?);
        Some(number)
    }

    /// Number of a string of the tags; a missing string is added
    fn string(&mut self, text: &str) -> Option<u16> {
        let at = match (0..self.strings.len()).find(|&at| self.strings.at(at) == text) {
            Some(at) => at,
            None => self.strings.push(text)?,
        };
        u16::try_from(at).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::tests::table;

    #[test]
    fn reads_tags() {
        let strings = table(&["NOUN", "Number", "Plur", "VERB", "NOUN"]);
        let tags = UdTags::read(strings, &[0, 1, 1, 2, 3, 0, 4, 0, 0, 0]).unwrap();
        assert_eq!(tags.len(), 4);
        let noun = tags.get(0).unwrap();
        assert_eq!(noun.pos(), "NOUN");
        assert_eq!(noun.feats().collect::<Vec<_>>(), [("Number", "Plur")]);
        assert_eq!(noun.feat("Number"), Some("Plur"));
        assert_eq!(noun.feat("Person"), None);
        assert_eq!(noun.feats_string(), "Number=Plur");
        assert_eq!(tags.get(1).unwrap().pos(), "VERB");
        assert_eq!(tags.get(1).unwrap().feats().len(), 0);
        assert_eq!(tags.get(1).unwrap().feats_string(), "");
        // Tags are equal by their strings, not by the numbers of the strings
        assert_eq!(tags.get(2), tags.get(3));
        assert_ne!(tags.get(0), tags.get(2));
        let unique: std::collections::HashSet<UdTag> = tags.iter().collect();
        assert_eq!(unique.len(), 3);
        assert!(tags.get(4).is_none());
        assert_eq!(
            format!("{:?}", tags.get(1).unwrap()),
            r#"UdTag { pos: "VERB", feats: [] }"#
        );
    }

    #[test]
    fn finds_and_adds_tags() {
        let strings = table(&["NOUN", "Number", "Plur"]);
        let mut tags = UdTags::read(strings, &[0, 1, 1, 2]).unwrap();
        assert_eq!(tags.find_or_add("NOUN", &[("Number", "Plur")]), Some(0));
        assert_eq!(tags.len(), 1);
        let name = tags.find_or_add("PROPN", &[("Number", "Sing")]).unwrap();
        assert_eq!(name, 1);
        let tag = tags.get(name).unwrap();
        assert_eq!(
            (tag.pos(), tag.feats_string()),
            ("PROPN", "Number=Sing".into())
        );
        // The strings of the table are kept once
        assert_eq!(tags.strings.len(), 5);
        assert_eq!(tags.find_or_add("PROPN", &[("Number", "Sing")]), Some(1));
        assert_eq!(tags.find_or_add("NOUN", &[]), Some(2));
        assert_eq!(tags.get(0).unwrap().feats_string(), "Number=Plur");
    }

    #[test]
    fn rejects_broken_tags() {
        for data in [&[0][..], &[0, 1, 1], &[0, 1, 1, 7], &[3, 0], &[1, 0]] {
            let strings = table(&["NOUN", "", "Plur"]);
            assert!(UdTags::read(strings, data).is_err(), "{data:?}");
        }
        assert!(UdTags::read(table(&["NOUN", "", "Plur"]), &[0, 1, 1, 2]).is_ok());
        assert_eq!(UdTags::read(table(&[]), &[]).unwrap().len(), 0);
    }
}
