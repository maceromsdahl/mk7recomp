use std::collections::BTreeMap;

pub const RESULT_OK: u32 = 0;
pub const RESULT_TIMEOUT: u32 = 0x0940_1BFE;
pub const RESULT_INVALID_HANDLE: u32 = 0xD8E0_07F7;
pub const RESULT_NOT_FOUND: u32 = 0xC880_4470;

pub const HANDLE_CURRENT_THREAD: u32 = 0xFFFF_8000;
pub const HANDLE_CURRENT_PROCESS: u32 = 0xFFFF_8001;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResetType {
    OneShot = 0,
    Sticky = 1,
    Pulse = 2,
}

#[derive(Debug, Clone)]
pub enum ServiceKind {
    Srv,
    Apt,
    FsUser,
    FsFile(u32),
    FsDir(u32),
    GspGpu,
    Dsp,
    HidUser,
    CfgU,
    PtmU,
    NdmU,
    Y2rU,
    Stub(&'static str),
}

#[derive(Debug, Clone)]
pub enum KObject {
    Event {
        signaled: bool,
        reset_type: ResetType,
        name: &'static str,
    },
    Mutex {
        locked: bool,
        owner_tid: u32,
        lock_count: u32,
    },
    Semaphore {
        count: i32,
        max_count: i32,
    },
    MemoryBlock {
        addr: u32,
        size: u32,
        mapped_addr: Option<u32>,
    },
    AddressArbiter,
    ResourceLimit,
    Thread {
        tid: u32,
        entry: u32,
        arg: u32,
        sp: u32,
        priority: i32,
        tls: u32,
    },
    Session {
        service: ServiceKind,
    },
    Port {
        name: String,
    },
}

pub struct HandleTable {
    next_handle: u32,
    objects: BTreeMap<u32, KObject>,
}

impl Default for HandleTable {
    fn default() -> Self {
        Self::new()
    }
}

impl HandleTable {
    pub fn new() -> Self {
        Self {
            next_handle: 0x0001_0000,
            objects: BTreeMap::new(),
        }
    }

    pub fn insert(&mut self, obj: KObject) -> u32 {
        let h = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(1);
        self.objects.insert(h, obj);
        h
    }

    pub fn get(&self, handle: u32) -> Option<&KObject> {
        self.objects.get(&handle)
    }

    pub fn get_mut(&mut self, handle: u32) -> Option<&mut KObject> {
        self.objects.get_mut(&handle)
    }

    pub fn close(&mut self, handle: u32) -> bool {
        self.objects.remove(&handle).is_some()
    }

    pub fn duplicate(&mut self, handle: u32) -> Option<u32> {
        let cloned = self.objects.get(&handle)?.clone();
        Some(self.insert(cloned))
    }

    pub fn is_signaled(&self, handle: u32) -> bool {
        match self.objects.get(&handle) {
            Some(KObject::Event { signaled, .. }) => *signaled,
            Some(KObject::Mutex { locked, .. }) => !*locked,
            Some(KObject::Semaphore { count, .. }) => *count > 0,
            Some(KObject::Thread { .. }) => true,
            _ => false,
        }
    }

    pub fn consume_signal(&mut self, handle: u32, caller_tid: u32) {
        if let Some(obj) = self.objects.get_mut(&handle) {
            match obj {
                KObject::Event {
                    signaled,
                    reset_type,
                    ..
                } => {
                    if *reset_type == ResetType::OneShot {
                        *signaled = false;
                    }
                }
                KObject::Mutex {
                    locked,
                    owner_tid,
                    lock_count,
                } => {
                    *locked = true;
                    *owner_tid = caller_tid;
                    *lock_count = lock_count.saturating_add(1);
                }
                KObject::Semaphore { count, .. } => {
                    if *count > 0 {
                        *count -= 1;
                    }
                }
                _ => {}
            }
        }
    }
}
