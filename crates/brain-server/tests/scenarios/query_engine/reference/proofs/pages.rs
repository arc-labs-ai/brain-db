use std::collections::{BTreeMap, BTreeSet};

use super::{Bundle, BundleKey, Decision, Image, Obligation, Read, Reason, Stop, View};

#[derive(Clone, Copy, Debug)]
pub struct Caps {
    pub slots: usize,
    pub sources: usize,
    pub bytes: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Sizes {
    pub framing: usize,
    pub bundle: usize,
    pub incidence: usize,
    pub ranked_hit: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Rank {
    pub source: Image,
    pub score: i64,
    pub excerpt_bytes: Option<usize>,
}

#[derive(Clone, Debug, Default)]
pub struct RankPool {
    pub hits: Vec<Rank>,
    pub stop: Option<Stop>,
    pub provider_available: bool,
}

#[derive(Clone, Debug)]
pub enum PageAdmission {
    Open,
    Revoked(BTreeSet<Image>),
    Stop(Stop),
    Missing,
}

#[derive(Clone, Debug)]
pub struct Paging {
    pub caps: Caps,
    pub sizes: Sizes,
    pub admissions: Vec<PageAdmission>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResultCount {
    Exact(usize),
    AtLeast(usize),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Delivery {
    Complete,
    Pending {
        after: BundleKey,
    },
    TooWide {
        slots: usize,
        sources: usize,
        bytes: usize,
    },
    Stopped(Reason),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Reader {
    Render,
    Abstain,
    Wait,
    Diagnose,
    Episodic { provider_calls: usize },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Page {
    pub bundles: Vec<BundleKey>,
    pub sources: BTreeSet<Image>,
    pub bytes: usize,
    pub pending_bundles: ResultCount,
    pub pending_incidences: ResultCount,
    pub owed: BTreeMap<Obligation, (usize, usize)>,
    pub optional: Vec<Rank>,
    pub optional_omissions: ResultCount,
    pub omitted_excerpts: usize,
    pub optional_stop: Option<Stop>,
    pub delivery: Delivery,
    pub decision: Decision,
    pub reader: Reader,
}

impl Page {
    fn new(bytes: usize) -> Self {
        Self {
            bundles: Vec::new(),
            sources: BTreeSet::new(),
            bytes,
            pending_bundles: ResultCount::Exact(0),
            pending_incidences: ResultCount::Exact(0),
            owed: BTreeMap::new(),
            optional: Vec::new(),
            optional_omissions: ResultCount::Exact(0),
            omitted_excerpts: 0,
            optional_stop: None,
            delivery: Delivery::Complete,
            decision: Decision::Discovery,
            reader: Reader::Diagnose,
        }
    }

    fn remaining(&mut self, bundles: &[Bundle], exact: bool) {
        self.pending_bundles = population(bundles.len(), exact);
        self.pending_incidences = population(
            bundles.iter().map(|bundle| bundle.witnesses.len()).sum(),
            exact,
        );
        for bundle in bundles {
            let (groups, incidences) = self
                .owed
                .entry(Obligation {
                    arm: bundle.key.arm,
                    member: bundle.key.member.clone(),
                    grounds: bundle.key.grounds,
                })
                .or_default();
            *groups += 1;
            *incidences += bundle.witnesses.len();
        }
    }

    fn finish(&mut self, decision: Decision, provider_available: bool) {
        self.reader = match decision {
            Decision::Complete(_) => Reader::Render,
            Decision::ScopedAbsence
            | Decision::Contradicted
            | Decision::Contested
            | Decision::AmbiguousValues => Reader::Abstain,
            Decision::Insufficient(Reason::PendingPage) => Reader::Wait,
            Decision::Discovery => Reader::Episodic {
                provider_calls: usize::from(provider_available && !self.optional.is_empty()),
            },
            Decision::Insufficient(_) | Decision::AmbiguousInterpretation => Reader::Diagnose,
        };
        self.decision = decision;
    }
}

fn population(count: usize, exact: bool) -> ResultCount {
    if exact {
        ResultCount::Exact(count)
    } else {
        ResultCount::AtLeast(count)
    }
}

fn sources(bundle: &Bundle) -> BTreeSet<Image> {
    bundle
        .witnesses
        .iter()
        .map(|witness| witness.source)
        .collect()
}

fn bundle_bytes(
    bundle: &Bundle,
    new_sources: &BTreeSet<Image>,
    sizes: Sizes,
    view: &View<'_>,
) -> usize {
    sizes.bundle
        + sizes.incidence * bundle.witnesses.len()
        + new_sources
            .iter()
            .map(|source| view.evidence[source].1)
            .sum::<usize>()
}

fn optional_pool(view: Option<&View<'_>>, rank: &RankPool) -> Vec<Rank> {
    let mut hits: Vec<_> = rank
        .hits
        .iter()
        .filter(|hit| {
            view.is_some_and(|view| {
                view.evidence.contains_key(&hit.source) && !view.revoked.contains(&hit.source.id)
            })
        })
        .cloned()
        .collect();
    hits.sort_by(|a, b| {
        b.score
            .cmp(&a.score)
            .then_with(|| a.source.cmp(&b.source))
            .then_with(|| b.excerpt_bytes.cmp(&a.excerpt_bytes))
    });
    let mut seen = BTreeSet::new();
    hits.retain(|hit| seen.insert(hit.source));
    hits
}

fn fill_optional(page: &mut Page, hits: &[Rank], view: &View<'_>, paging: &Paging) {
    for hit in hits {
        let new_source = !page.sources.contains(&hit.source);
        let bytes = paging.sizes.ranked_hit
            + if new_source {
                view.evidence[&hit.source].1
            } else {
                0
            };
        if page.bundles.len() + page.optional.len() == paging.caps.slots {
            break;
        }
        if page.sources.len() + usize::from(new_source) > paging.caps.sources
            || page.bytes + bytes > paging.caps.bytes
        {
            continue;
        }
        let mut hit = hit.clone();
        let offered_excerpt = hit.excerpt_bytes.is_some();
        hit.excerpt_bytes = hit
            .excerpt_bytes
            .filter(|excerpt| page.bytes + bytes + excerpt <= paging.caps.bytes);
        page.omitted_excerpts += usize::from(offered_excerpt && hit.excerpt_bytes.is_none());
        page.bytes += bytes + hit.excerpt_bytes.unwrap_or(0);
        page.sources.insert(hit.source);
        page.optional.push(hit);
    }
}

pub fn pack(
    read: &mut Read,
    view: Option<&View<'_>>,
    decision: Decision,
    rank: &RankPool,
    paging: &Paging,
) {
    let exact = read.coverage.values().all(|status| status.stop().is_none());
    let hits = optional_pool(view, rank);
    let mut position = 0;
    let mut revoked = BTreeSet::new();
    let mut delivered = BTreeSet::new();
    loop {
        let mut page = Page::new(paging.sizes.framing.min(paging.caps.bytes));
        let admission = paging.admissions.get(read.pages.len());
        let stop = match admission {
            Some(PageAdmission::Stop(stop)) => Some(Reason::Coverage(*stop)),
            Some(PageAdmission::Missing) => Some(Reason::MissingPage),
            Some(PageAdmission::Revoked(images)) => {
                revoked.extend(images.iter().copied());
                delivered
                    .iter()
                    .any(|image| revoked.contains(image))
                    .then_some(Reason::Coverage(Stop::Source))
            }
            Some(PageAdmission::Open) | None => None,
        };
        if let Some(reason) = stop {
            page.delivery = Delivery::Stopped(reason);
        }
        if let Some(view) = view {
            while page.delivery == Delivery::Complete {
                let Some(bundle) = read.required.get(position) else {
                    break;
                };
                let images = sources(bundle);
                if images.iter().any(|image| revoked.contains(image)) {
                    page.delivery = Delivery::Stopped(Reason::Coverage(Stop::Source));
                    break;
                }
                let new_images: BTreeSet<_> = images.difference(&page.sources).copied().collect();
                let cost = bundle_bytes(bundle, &new_images, paging.sizes, view);
                if paging.sizes.framing > paging.caps.bytes
                    || page.bundles.len() == paging.caps.slots
                    || page.sources.len() + new_images.len() > paging.caps.sources
                    || page.bytes + cost > paging.caps.bytes
                {
                    let need =
                        paging.sizes.framing + bundle_bytes(bundle, &images, paging.sizes, view);
                    page.delivery = if paging.caps.slots == 0
                        || images.len() > paging.caps.sources
                        || need > paging.caps.bytes
                    {
                        Delivery::TooWide {
                            slots: 1,
                            sources: images.len(),
                            bytes: need,
                        }
                    } else {
                        Delivery::Pending {
                            after: page
                                .bundles
                                .last()
                                .expect("whole bundle fits on empty page")
                                .clone(),
                        }
                    };
                    break;
                }
                page.bundles.push(bundle.key.clone());
                page.bytes += cost;
                page.sources.extend(new_images);
                delivered.extend(images);
                position += 1;
            }
            if page.delivery == Delivery::Complete
                && exact
                && paging.sizes.framing <= paging.caps.bytes
            {
                let allowed: Vec<_> = hits
                    .iter()
                    .filter(|hit| !revoked.contains(&hit.source))
                    .cloned()
                    .collect();
                fill_optional(&mut page, &allowed, view, paging);
            }
        }
        if matches!(
            page.delivery,
            Delivery::Stopped(Reason::Coverage(Stop::Source))
        ) {
            page.remaining(&[], false);
        } else {
            page.remaining(&read.required[position..], exact);
        }
        page.optional_stop = rank.stop;
        let admitted_hits = hits
            .iter()
            .filter(|hit| !revoked.contains(&hit.source))
            .count();
        page.optional_omissions =
            population(admitted_hits - page.optional.len(), rank.stop.is_none());
        let disposition = match page.delivery {
            Delivery::Complete => decision.clone(),
            Delivery::Pending { .. } => Decision::Insufficient(Reason::PendingPage),
            Delivery::TooWide { .. } => Decision::Insufficient(Reason::ProofTooWide),
            Delivery::Stopped(reason) => Decision::Insufficient(reason),
        };
        let pending = matches!(page.delivery, Delivery::Pending { .. });
        page.finish(disposition, rank.provider_available);
        read.decision = page.decision.clone();
        read.pages.push(page);
        if !pending {
            break;
        }
    }
}
