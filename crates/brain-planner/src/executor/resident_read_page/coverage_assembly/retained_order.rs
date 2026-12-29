//! An ordered selection whose live capacity belongs to the read grant.

use std::cmp::Ordering;

use crate::query::{QueryStop, Scratch, WorkBudget};

pub struct RetainedOrder<T> {
    nodes: Scratch<Node<T>>,
    root: Option<usize>,
}

struct Node<T> {
    value: T,
    left: Option<usize>,
    right: Option<usize>,
    height: usize,
}

impl<T> RetainedOrder<T> {
    pub fn new(quota: Option<usize>, budget: &WorkBudget) -> Result<Self, QueryStop> {
        let mut nodes = Scratch::default();
        nodes.ensure(quota.unwrap_or(0), budget)?;
        Ok(Self { nodes, root: None })
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn into_values(self) -> impl Iterator<Item = T> {
        self.nodes.into_iter().map(|node| node.value)
    }

    pub fn include(
        &mut self,
        value: T,
        quota: Option<usize>,
        budget: &mut WorkBudget,
        compare: impl Fn(&T, &T, &mut WorkBudget) -> Result<Ordering, QueryStop>,
    ) -> Result<(), QueryStop> {
        let mut cursor = self.root;
        while let Some(at) = cursor {
            let node = &self.nodes[at];
            cursor = match compare(&value, &node.value, budget)? {
                Ordering::Less => node.left,
                Ordering::Greater => node.right,
                Ordering::Equal => return Ok(()),
            };
        }
        let replacement = if quota == Some(self.len()) {
            let root = self.root.expect("a witness quota is nonzero");
            let mut last = root;
            while let Some(right) = self.nodes[last].right {
                budget.charge(1)?;
                last = right;
            }
            if compare(&value, &self.nodes[last].value, budget)? != Ordering::Less {
                return Ok(());
            }
            self.root = self.remove_max(root, budget)?;
            Some(last)
        } else {
            None
        };
        let node = Node {
            value,
            left: None,
            right: None,
            height: 1,
        };
        let index = if let Some(index) = replacement {
            self.nodes[index] = node;
            index
        } else {
            self.nodes.push(node, budget)?;
            self.nodes.len() - 1
        };
        self.root = Some(self.insert(self.root, index, budget, &compare)?);
        Ok(())
    }

    fn remove_max(
        &mut self,
        root: usize,
        budget: &mut WorkBudget,
    ) -> Result<Option<usize>, QueryStop> {
        budget.charge(1)?;
        let Some(right) = self.nodes[root].right else {
            return Ok(self.nodes[root].left);
        };
        self.nodes[root].right = self.remove_max(right, budget)?;
        Ok(Some(self.balance(root)))
    }

    fn insert(
        &mut self,
        root: Option<usize>,
        index: usize,
        budget: &mut WorkBudget,
        compare: &impl Fn(&T, &T, &mut WorkBudget) -> Result<Ordering, QueryStop>,
    ) -> Result<usize, QueryStop> {
        let Some(root) = root else { return Ok(index) };
        if compare(&self.nodes[index].value, &self.nodes[root].value, budget)? == Ordering::Less {
            self.nodes[root].left =
                Some(self.insert(self.nodes[root].left, index, budget, compare)?);
        } else {
            self.nodes[root].right =
                Some(self.insert(self.nodes[root].right, index, budget, compare)?);
        }
        Ok(self.balance(root))
    }

    fn height(&self, at: Option<usize>) -> usize {
        at.map_or(0, |index| self.nodes[index].height)
    }

    fn refresh(&mut self, root: usize) {
        let node = &self.nodes[root];
        self.nodes[root].height = 1 + self.height(node.left).max(self.height(node.right));
    }

    fn rotate_left(&mut self, root: usize) -> usize {
        let pivot = self.nodes[root].right.expect("right-heavy branch");
        self.nodes[root].right = self.nodes[pivot].left;
        self.nodes[pivot].left = Some(root);
        self.refresh(root);
        self.refresh(pivot);
        pivot
    }

    fn rotate_right(&mut self, root: usize) -> usize {
        let pivot = self.nodes[root].left.expect("left-heavy branch");
        self.nodes[root].left = self.nodes[pivot].right;
        self.nodes[pivot].right = Some(root);
        self.refresh(root);
        self.refresh(pivot);
        pivot
    }

    fn balance(&mut self, root: usize) -> usize {
        let Node { left, right, .. } = self.nodes[root];
        let (left_height, right_height) = (self.height(left), self.height(right));
        if left_height > right_height + 1 {
            let left = left.expect("left-heavy branch");
            if self.height(self.nodes[left].right) > self.height(self.nodes[left].left) {
                self.nodes[root].left = Some(self.rotate_left(left));
            }
            return self.rotate_right(root);
        }
        if right_height > left_height + 1 {
            let right = right.expect("right-heavy branch");
            if self.height(self.nodes[right].left) > self.height(self.nodes[right].right) {
                self.nodes[root].right = Some(self.rotate_right(right));
            }
            return self.rotate_left(root);
        }
        self.refresh(root);
        root
    }
}
